# Third-party notices

## Contained in this repository

- `lingbot_map2_mps/cache.py` and `lingbot_map2_mps/model.py` are modified versions of code from
  [LingBot-Map 2.0](https://github.com/Robbyant/lingbot-map-v2), copyright 2026 The Robbyant Team Authors,
  licensed under [CC BY-NC 4.0](../LICENSE), provided as-is and without warranties (section 5 of the license).
  The changes are listed in [CHANGES.md](../CHANGES.md). They are published under the same license.

- `docs/images/cover.png`, `depth.png` and `path.svg`, also in `docs/images/de`: computed by LifeGood with this port from the
  [KITTI odometry data](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) by Andreas Geiger, Philip Lenz and Raquel
  Urtasun, licensed under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/), and published under the
  same license.

## Needed at run time, not contained here

The original package and its weights are installed from their authors. Parts of them have their own terms,
which apply to everyone who installs or uses them:

- [DINOv3](https://github.com/facebookresearch/dinov3) by Meta: [DINOv3 License](DINOv3-License.txt).
- The encoder adaptation from [VGGT-Omega](https://github.com/facebookresearch/vggt-omega) by Meta:
  [FAIR Noncommercial Research License v1](FAIR-Noncommercial-Research-License-v1.txt), including its
  Acceptable Use Policy.
- Files from the DINOv2, VGGT and LingBot-Map lineage: [Apache License 2.0](Apache-2.0.txt).
- Weights `robbyant/lingbot-map-v2-base-streaming`: CC BY-NC 4.0, The Robbyant Team.

The original project's own notice is kept unchanged in [THIRD_PARTY_UPSTREAM.md](THIRD_PARTY_UPSTREAM.md); its
relative links refer to the original repository.
