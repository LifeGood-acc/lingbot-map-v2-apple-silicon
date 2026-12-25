# Copyright 2026 LifeGood. Licensed under CC BY-NC 4.0, see LICENSE.

"""Unofficial Apple Silicon (MPS) port of the LingBot-Map 2.0 base streaming model."""

__version__ = "0.1.0"
__all__ = ["StreamingModel", "PagedKVCache"]


def __getattr__(name):
    if name == "StreamingModel":
        from .model import StreamingModel
        return StreamingModel
    if name == "PagedKVCache":
        from .cache import PagedKVCache
        return PagedKVCache
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
