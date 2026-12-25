# Changes against the original

Original: <https://github.com/Robbyant/lingbot-map-v2>, commit
`27cf2bde062058c0dda854016b9b57322b8237d8`, copyright 2026 The Robbyant Team Authors, CC BY-NC 4.0.

| File here | Adapted from | What was changed |
|---|---|---|
| `lingbot_map2_mps/cache.py` | `lingbot_map2/layers/flashinfer_cache.py` | Pages, page list, commit and rollback are those of the original. Only the FlashInfer call is replaced, by `index_select` over the listed pages and PyTorch `scaled_dot_product_attention`. CPU offloading is removed. A last non-keyframe is allowed when the capacity is used up. |
| `lingbot_map2_mps/model.py` | `lingbot_map2/aggregator/stream.py`, `lingbot_map2/models/gcr_stream.py` | CUDA autocast replaced by MPS autocast. Rotary phases are built on the CPU and used as `complex64` (an option the original class already has), because MPS has no `float64`/`complex128`; the original rotates in double precision by default. Backbone in bf16 as in the original, optionally fp16 or fp32. `torch.compile`, KV offloading and pose-only mode are left out. A generator over frames replaces the `online()` call. |

New files by LifeGood: `lingbot_map2_mps/__init__.py`, `lingbot_map2_mps/__main__.py`, `tests/`,
`README.md`, `README.de.md`, `CHANGES.md`, `LICENSES/THIRD_PARTY.md`, `pyproject.toml`, `assets/`, `docs/images/`.

Not changed and not copied: all network layers, the DINOv3 encoder, camera and depth heads, image
preprocessing, keyframe selection, checksum test and weights. They are used from the original package.
