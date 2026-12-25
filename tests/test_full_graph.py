# Copyright 2026 LifeGood. Licensed under CC BY-NC 4.0, see LICENSE.

"""Whole network with random numbers instead of weights: original stream against the port.

Checks the computation, not the quality of the model. Needs roughly 10 GB of memory, so
it only runs with RUN_SLOW=1."""

import functools
import os
import unittest

import reference
import torch


def build():
    from lingbot_map2.models.gcr_base import NativeModel
    from lingbot_map2.utils.checkpoint import CheckpointConfig

    torch.manual_seed(3)
    config = CheckpointConfig(name="random", sha256="1" * 64, scale_frames=2, sliding_window=3,
                              max_frames=32, width=96, height=64)
    native = NativeModel("max", max_frames=32).eval()
    with torch.no_grad():
        for token in (native.aggregator.camera_token, native.aggregator.register_token):
            torch.nn.init.normal_(token, std=0.02)
        for module in native.modules():
            if type(module).__name__ == "LayerScale":
                module.gamma.fill_(0.3)  # otherwise the context would hardly matter
        # Random poses can have a field of view of zero, hence an infinite focal length.
        pose, depth = native.camera_head.pose_branch.fc2, native.depth_head.scratch.output_conv2[-1]
        pose.weight.mul_(0.1)
        depth.weight.mul_(0.1)
        pose.bias.copy_(torch.tensor([0, 0, 0, 0, 0, 0, 0.25, 0.25, 0.25]))
    return native, config


def difference(first, second):
    return max(float(max(abs(a[k] - b[k]).max() for a, b in zip(first, second)) / max(abs(b[k]).max() for b in second))
               for k in ("pose_enc", "depth", "depth_conf"))


@unittest.skipUnless(os.environ.get("RUN_SLOW") == "1", "set RUN_SLOW=1")
class FullGraphTest(unittest.TestCase):
    def test_port_matches_original(self):
        reference.install()
        from lingbot_map2.aggregator import stream as original
        from lingbot_map2.models.gcr_stream import GCRStream
        from lingbot_map2_mps import StreamingModel

        native, config = build()
        frames = [torch.rand(1, 1, 3, 64, 96) for _ in range(16)]
        keep = [True] * 7 + [False, False, True, False, True, True, False, True, True]
        cache = original.PagedKVCache
        original.PagedKVCache = functools.partial(cache, dtype=torch.float32)
        try:
            owner = GCRStream(native, config)
            stream = owner._stream = original.Stream(owner)
            expected = [r for r in (stream.online(f[0, 0], persistent=p) for f, p in zip(frames, keep)) if r is not None]
            stream.close()
        finally:
            original.PagedKVCache = cache
        port = StreamingModel(native, config, device="cpu", dtype="fp32")
        same = difference(list(port.stream(frames, keep)), expected)
        other = difference(list(port.stream(frames, [True] * 16)), expected)
        print(f"\nlargest relative difference: port {same:.1e}, wrong keyframes {other:.1e}")
        self.assertLess(same, 1e-3)
        self.assertGreater(other, 10 * same)
        if torch.backends.mps.is_available():
            cpu = list(port.stream(frames, keep))
            gpu = difference(list(StreamingModel(native, config, device="mps", dtype="fp32").stream(frames, keep)), cpu)
            print(f"MPS fp32 against CPU fp32: {gpu:.1e}")
            self.assertLess(gpu, 1e-2)


if __name__ == "__main__":
    unittest.main()
