# Copyright 2026 LifeGood. Licensed under CC BY-NC 4.0, see LICENSE.

"""The paged cache against a plain list of all past frames. No weights, no GPU, seconds."""

import unittest

import torch
from lingbot_map2_mps.cache import PagedKVCache

LAYERS, HEADS, DIM, SPECIAL = 2, 3, 8, 5


def largest_error(patches, scale, window, persistent, wrong=()):
    """Largest absolute difference; frames in ``wrong`` get the wrong persistence flag."""
    torch.manual_seed(0)
    cache = PagedKVCache(layers=LAYERS, heads=HEADS, dim=DIM, patches=patches, special=SPECIAL, scale=scale,
                         window=window, capacity=len(persistent), device="cpu", dtype=torch.float32)
    history, worst = [], 0.0
    for frame, keep in enumerate(persistent):
        key, value, query = (torch.randn(LAYERS, SPECIAL + patches, HEADS, DIM) for _ in range(3))
        frames, now = history + [(key, value)], len(history)
        # Visible: patches of the prefix and of the newest `window` frames, special tokens of all frames.
        seen = [i for i in range(now + 1) if i < scale or i > now - window]
        cache.begin()
        for layer in range(LAYERS):
            cache.write(layer, key[layer], value[layer])
            k, v = (torch.cat([frames[i][bank][layer, SPECIAL:] for i in seen]
                              + [f[bank][layer, :SPECIAL] for f in frames]).transpose(0, 1) for bank in (0, 1))
            q = query[layer].transpose(0, 1)
            expected = (torch.softmax(q @ k.transpose(1, 2) / DIM ** 0.5, dim=-1) @ v).transpose(0, 1)
            worst = max(worst, float((cache.run(layer, query[layer]) - expected).abs().max()))
        if keep:
            history = frames
        cache.commit() if keep != (frame in wrong) else cache.rollback()
    return worst


class CacheTest(unittest.TestCase):
    def test_same_context_as_plain_list(self):
        mixed = [i < 2 or i % 3 != 1 for i in range(30)]
        for patches, scale, window in ((7, 2, 3), (12, 2, 5), (5, 1, 1), (3, 2, 4), (6, 2, 40)):
            for persistent in ([True] * 30, mixed):
                with self.subTest(patches=patches, scale=scale, window=window, mixed=persistent is mixed):
                    self.assertLess(largest_error(patches, scale, window, persistent), 1e-5)

    def test_would_notice_a_wrong_context(self):
        self.assertGreater(largest_error(7, 2, 3, [True] * 30, wrong={10}), 1e-2)

    def test_capacity(self):
        cache = PagedKVCache(layers=1, heads=1, dim=4, patches=3, scale=1, window=1, capacity=1, device="cpu")
        x = torch.zeros(8, 1, 4)
        cache.begin()
        cache.write(0, x, x)
        cache.commit()
        cache.begin()
        cache.write(0, x, x)
        cache.rollback()  # one transient frame still fits
        cache.begin()
        cache.write(0, x, x)
        with self.assertRaises(ValueError):
            cache.commit()


if __name__ == "__main__":
    unittest.main()
