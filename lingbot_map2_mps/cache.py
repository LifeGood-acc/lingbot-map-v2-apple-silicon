# Copyright 2026 The Robbyant Team Authors. All rights reserved.
# Modifications copyright 2026 LifeGood.
# Licensed under CC BY-NC 4.0, see LICENSE. Unofficial; not endorsed by the original authors.
#
# MODIFIED: this is lingbot_map2/layers/flashinfer_cache.py of
# https://github.com/Robbyant/lingbot-map-v2 (commit 27cf2bde062058c0dda854016b9b57322b8237d8).
# The FlashInfer call is replaced by torch.index_select and
# torch.nn.functional.scaled_dot_product_attention; CPU offloading is removed.

"""Paged patch/special KV storage of the original, with plain PyTorch attention."""

import collections
import math

import torch
from torch.nn import functional as F


class PagedKVCache:
    """An all-layer append transaction with prefix, window and special-token pages.

    One physical page per frame's patch tokens; all chronological special tokens
    occupy a packed tail. Only page IDs change on eviction or rollback. One free
    patch page and uncommitted special slots protect live state from failed heads.
    """

    def __init__(self, *, layers, heads, dim, patches, special=5, scale=8, window=64,
                 capacity=1024, device="mps", dtype=torch.bfloat16):
        if min(layers, heads, dim, patches, special, scale, window) <= 0:
            raise ValueError("paged cache dimensions, prefix and window must be positive")
        if capacity < scale:
            raise ValueError("capacity must accommodate the initialization prefix")
        self.layers, self.patches, self.special = layers, patches, special
        self.scale, self.window, self.capacity = scale, window, capacity
        self.device, self.dtype = torch.device(device), dtype
        # One extra patch page makes failed/transient steps independent of eviction.
        self.patch_pages = min(scale + window, capacity) + 1
        self.special_pages = math.ceil((capacity + 1) * special / patches)
        shape = (self.patch_pages + self.special_pages, 2, patches, heads, dim)
        self.pool = [torch.empty(shape, device=device, dtype=dtype) for _ in range(layers)]
        self.active = collections.deque()
        self.free = list(range(self.patch_pages - 1, -1, -1))
        self.count = 0
        self.pending = None

    def begin(self):
        if self.pending is not None:
            raise RuntimeError("nested append")
        if self.count > self.capacity:
            raise ValueError("keyframe capacity reached")
        page = self.free[-1]
        active = list(self.active) + [(self.count, page)]
        active = [(i, p) for i, p in active
                  if i < self.scale or i >= max(self.scale, self.count + 1 - self.window)]
        tokens = (self.count + 1) * self.special
        special_pages = math.ceil(tokens / self.patches)
        pages = [p for _, p in active] + list(range(self.patch_pages, self.patch_pages + special_pages))
        # Every page is full except the last one, which holds the newest special tokens.
        visible = (len(pages) - 1) * self.patches + (tokens % self.patches or self.patches)
        self.pending = {"page": page, "written": set(), "visible": visible,
                        "pages": torch.tensor(pages, device=self.device)}

    def write(self, layer, k, v):
        """[patches+special, heads, dim], specials first, post-RoPE K."""
        if self.pending is None or layer in self.pending["written"]:
            raise RuntimeError("invalid write")
        page = self.pending["page"]
        for bank, x in enumerate((k, v)):
            self.pool[layer][page, bank].copy_(x[self.special:])
            start, done = self.count * self.special, 0
            while done < self.special:
                p, off = divmod(start + done, self.patches)
                take = min(self.special - done, self.patches - off)
                self.pool[layer][self.patch_pages + p, bank, off:off + take].copy_(x[done:done + take])
                done += take
        self.pending["written"].add(layer)

    def run(self, layer, q):
        """Attention of [tokens, heads, dim] queries over the listed pages."""
        if self.pending is None or layer not in self.pending["written"]:
            raise RuntimeError("query before write")
        pages = self.pool[layer].index_select(0, self.pending["pages"])
        key, value = (pages[:, bank].flatten(0, 1)[:self.pending["visible"]].transpose(0, 1)[None]
                      for bank in (0, 1))
        output = F.scaled_dot_product_attention(q.transpose(0, 1)[None].to(self.dtype), key, value)
        return output[0].transpose(0, 1)

    def commit(self):
        if self.pending is None or len(self.pending["written"]) != self.layers:
            raise RuntimeError("incomplete append")
        if self.count >= self.capacity:
            raise ValueError("keyframe capacity reached")
        page = self.free.pop()
        assert page == self.pending["page"]
        self.active.append((self.count, page))
        self.count += 1
        while len(self.active) > self.scale + self.window:
            _, page = self.active[self.scale]
            del self.active[self.scale]
            self.free.append(page)
        self.pending = None

    def rollback(self):
        # Writes affected only a free patch page and invisible special tail slots.
        self.pending = None
