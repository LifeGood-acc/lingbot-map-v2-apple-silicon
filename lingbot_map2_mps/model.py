# Copyright 2026 The Robbyant Team Authors. All rights reserved.
# Modifications copyright 2026 LifeGood.
# Licensed under CC BY-NC 4.0, see LICENSE. Unofficial; not endorsed by the original authors.
#
# MODIFIED: the streaming step is adapted from lingbot_map2/aggregator/stream.py, the
# loading and precision rules from lingbot_map2/models/gcr_stream.py of
# https://github.com/Robbyant/lingbot-map-v2 (commit 27cf2bde062058c0dda854016b9b57322b8237d8).
# See CHANGES.md. Network layers, heads and preprocessing are imported from the
# original package and are not contained in this repository.

"""LingBot-Map 2.0 base streaming model on Apple GPUs (PyTorch MPS)."""

import contextlib
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from lingbot_map2.aggregator.base import finish_global, pack_tokens, unpack_tokens
from lingbot_map2.layers.rope import apply_rotary_emb
from lingbot_map2.models.gcr_base import NativeModel
from lingbot_map2.utils.checkpoint import HF_MODEL_ID, hub_checkpoint, resolve_checkpoint
from lingbot_map2.utils.load_fn import load_images, uniform_keyframe_ids
from lingbot_map2.utils.pose_enc import decode_predictions

from .cache import PagedKVCache

# Revision of the weight repository this port was written against.
WEIGHTS_REVISION = "b089a8a9a0899aadfcff2a632effd4abe78913aa"
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
SPECIAL = 5  # one camera token and four register tokens per frame
FEATURE_LAYERS = (4, 11, 17, 23)


class StreamingModel:
    """Forward-only online reconstruction. One stream at a time, not thread-safe."""

    def __init__(self, native, config, *, device="mps", dtype="bf16"):
        self.config, self.device, self.dtype_name = config, torch.device(device), dtype
        self.dtype = DTYPES[dtype]
        native.eval()
        aggregator = native.aggregator
        if self.dtype != torch.float32:
            # As in the original: only Linear/Conv2d weights of the backbone are reduced;
            # norms, rotary phases, camera head and depth head stay in float32.
            for module in aggregator.modules():
                if isinstance(module, (torch.nn.Linear, torch.nn.Conv2d)):
                    module.to(dtype=self.dtype)
        aggregator.position_getter.position_cache.clear()
        self.native = native.to(self.device)
        # MPS has no float64/complex128: build the phases on the CPU, then use complex64.
        build = aggregator.rope3d.forward

        def phases(*args, device=None, **kwargs):
            freqs = build(*args, device=torch.device("cpu"), **kwargs)
            return freqs.to(torch.complex64).to(self.device)

        aggregator.rope3d.forward = phases

    @classmethod
    def from_pretrained(cls, weights=None, *, device="mps", dtype="bf16"):
        """Load verified Safetensors weights.

        ``weights`` is a folder with ``model.safetensors``, ``config.json`` and
        ``SHA256SUMS``. Without it the files are fetched from the authors' Hugging Face
        repository into the usual cache. They are never bundled with this package.
        """
        from safetensors.torch import load_file

        if weights is None:
            path, config = hub_checkpoint(HF_MODEL_ID, revision=WEIGHTS_REVISION)
        else:
            path, config = Path(weights) / "model.safetensors", Path(weights) / "config.json"
        path, spec, _ = resolve_checkpoint(path, config)  # raises on a wrong SHA-256
        native = NativeModel(spec.spatial_rope, max_frames=spec.max_frames)
        native.load_state_dict(load_file(str(path), device="cpu"), strict=True)
        return cls(native, spec, device=device, dtype=dtype)

    def _autocast(self):
        if self.dtype == torch.float32:
            return contextlib.nullcontext()
        return torch.autocast(self.device.type, dtype=self.dtype)

    @torch.inference_mode()
    def stream(self, frames, persistent):
        """Yield predictions: first the initialization frames together, then one by one.

        ``frames``: iterable of float32 ``[1, 1, 3, H, W]`` tensors in [0, 1], H and W
        multiples of 16. ``persistent``: one bool per frame, True for keyframes. A
        transient frame gets a prediction but is not kept as context.
        """
        prefix, native = self.config.scale_frames, self.native
        aggregator, frames = native.aggregator, iter(frames)
        persistent = [bool(x) for x in persistent]
        if len(persistent) < prefix or not all(persistent[:prefix]):
            raise ValueError(f"need at least {prefix} frames; the first {prefix} must be persistent")
        if sum(persistent) + (not persistent[-1]) > self.config.max_frames:
            raise ValueError("more keyframes than the model's temporal capacity")
        cache, camera, done = None, None, 0
        while done < len(persistent):
            count = prefix if done == 0 else 1
            images = torch.cat([next(frames) for _ in range(count)], dim=1).to(self.device)
            height, width = images.shape[-2:]
            keep, start = persistent[done], 0 if cache is None else cache.count
            features, prefix_kv = {}, []
            if cache is not None:
                cache.begin()
            with self._autocast():
                tokens, spatial, temporal = aggregator.embed(images, start)
                patches, channels = tokens.shape[-2:]
                phases = pack_tokens(temporal.reshape(1, 1, count, patches, -1), SPECIAL)
                for layer, block in enumerate(aggregator.global_blocks):
                    local = aggregator.frame_blocks[layer](
                        tokens.reshape(count, patches, channels), pos=spatial
                    ).reshape(1, count, patches, channels)
                    packed = pack_tokens(local, SPECIAL)
                    query, key, value = block.attn.project(block.norm1(packed))
                    query, key = apply_rotary_emb(query, phases), apply_rotary_emb(key, phases)
                    if cache is None:
                        output = F.scaled_dot_product_attention(
                            query.to(self.dtype), key.to(self.dtype), value.to(self.dtype))[0].transpose(0, 1)
                    key = unpack_tokens(key, count, patches, SPECIAL)
                    value = unpack_tokens(value, count, patches, SPECIAL)
                    if cache is None:
                        prefix_kv.append((key.to(self.dtype), value.to(self.dtype)))
                    else:
                        cache.write(layer, key[0, :, 0].transpose(0, 1), value[0, :, 0].transpose(0, 1))
                        output = cache.run(layer, query[0].transpose(0, 1))
                    tokens = unpack_tokens(
                        finish_global(block, packed, output), count, patches, SPECIAL)
                    if layer in FEATURE_LAYERS:
                        features[layer] = torch.cat((local, tokens), dim=-1)
            poses, new_camera = native.camera_head(features[FEATURE_LAYERS[-1]].float(), camera)
            depth, confidence = native.depth_head(
                [features[i].float() for i in FEATURE_LAYERS], images=images.float(), patch_start_idx=SPECIAL)
            result = decode_predictions(
                {"pose_enc": poses, "depth": depth, "depth_conf": confidence},
                (height, width), output_device=torch.device("cpu"))
            del features, poses, depth, confidence
            if cache is None:
                cache = PagedKVCache(
                    layers=len(prefix_kv), heads=prefix_kv[0][0].shape[1], dim=prefix_kv[0][0].shape[-1],
                    patches=patches - SPECIAL, special=SPECIAL, scale=prefix, window=self.config.sliding_window,
                    capacity=sum(persistent), device=self.device, dtype=self.dtype)
                for index in range(count):
                    cache.begin()
                    for layer, (key, value) in enumerate(prefix_kv):
                        cache.write(layer, key[0, :, index].transpose(0, 1), value[0, :, index].transpose(0, 1))
                    cache.commit()
                prefix_kv.clear()
            elif keep:
                cache.commit()
            else:
                cache.rollback()
            if keep:
                camera = new_camera
            done += count
            yield result

    def run(self, paths, *, width=None, height=None, keyframe_interval=None, progress=None):
        """Reconstruct an ordered list of image files.

        Returns ``poses_c2w [N,4,4]``, ``intrinsics [N,3,3]``, ``depth [N,H,W]``,
        ``depth_conf [N,H,W]``, ``keyframes`` and ``seconds_per_frame``. OpenCV axes
        (x right, y down, z forward); depth and translation share one arbitrary scale.
        """
        paths = list(paths)
        width, height = width or self.config.width, height or self.config.height
        keyframes = uniform_keyframe_ids(
            len(paths), prefix=self.config.scale_frames, interval=keyframe_interval)
        chosen, parts, started = set(keyframes), [], time.monotonic()
        images = (load_images([path], width, height) for path in paths)
        for result in self.stream(images, [i in chosen for i in range(len(paths))]):
            parts.append(result)
            if progress:
                progress(sum(len(x["poses_c2w"]) for x in parts), len(paths))
        output = {k: np.concatenate([x[k] for x in parts])
                  for k in ("poses_c2w", "intrinsics", "depth", "depth_conf")}
        output["depth"] = output["depth"][..., 0]
        output["keyframes"] = np.asarray(keyframes)
        output["seconds_per_frame"] = (time.monotonic() - started) / len(paths)
        return output
