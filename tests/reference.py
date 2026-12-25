# Copyright 2026 LifeGood. Licensed under CC BY-NC 4.0, see LICENSE.

"""Stand-in for the FlashInfer calls of the original cache, so that its unmodified code
runs without CUDA and can serve as the reference."""

import sys
import types

import torch


class PagedAttention:
    def __init__(self, *args, **kwargs):
        pass

    def plan(self, query_ptr, page_ptr, pages, last_page, heads, kv_heads, dim, page_size, **kwargs):
        self.pages = pages.long()
        self.tokens = (len(pages) - 1) * page_size + int(last_page[0])

    def run(self, query, pool):
        key, value = (pool[self.pages, bank].flatten(0, 1)[: self.tokens].transpose(0, 1)[None] for bank in (0, 1))
        output = torch.nn.functional.scaled_dot_product_attention(query.transpose(0, 1)[None], key, value)
        return output[0].transpose(0, 1)


def install():
    sys.modules["flashinfer"] = types.SimpleNamespace(BatchPrefillWithPagedKVCacheWrapper=PagedAttention)
