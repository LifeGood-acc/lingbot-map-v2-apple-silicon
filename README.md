# LingBot-Map V2 for Apple Silicon (unofficial)

English · [Deutsch](README.de.md)

<img src="assets/icon.svg" width="96" height="96" alt="Icon: a chip with a green camera path and three yellow points">

This package runs the base streaming model of
**[LingBot-Map 2.0 (lingbot-map-v2)](https://github.com/Robbyant/lingbot-map-v2)** by the Robbyant team on the GPU of Apple Silicon Macs
(PyTorch MPS). The original needs an NVIDIA GPU with CUDA and FlashInfer. Input is a folder of video frames, output is
one camera pose, one set of intrinsics and one depth map per frame.

> **Original project:** [Robbyant/lingbot-map-v2](https://github.com/Robbyant/lingbot-map-v2) ·
> [paper](https://arxiv.org/abs/2611.36099) · [weights](https://huggingface.co/robbyant/lingbot-map-v2-base-streaming)
>
> **Unofficial.** Not made, supported or endorsed by the authors of LingBot-Map 2.0, Robbyant or Meta.
> **Non-commercial use only.** See [License](#license).

![A car ride through a town seen from above: a white camera path runs through 3D points of streets and houses](docs/images/cover.png)

*Real output of this port: camera path and 3D points of KITTI sequence 07, computed only from the video frames. The color
shows the height.*

[How it works](#how-it-works) · [Install](#install) · [Use](#use) · [Measured](#measured) · [Limits](#limits) ·
[Tests](#tests) · [License](#license)

## How it works

![Video frames go through the original network and the parts of this repository on the Mac GPU and become camera positions, lens data and depth maps](docs/images/workflow.svg)

The network and its weights stay the original ones. This repository replaces only what needs CUDA: the streaming loop and
the memory of past frames. [CHANGES.md](CHANGES.md) lists every change.

## Install

Python 3.10 or newer, on a Mac with Apple Silicon. **These steps have not been tested on a fresh system yet.** The code
itself was run from working copies of this repository and the original. Please open an issue if a step fails.

```bash
python -m venv .venv && source .venv/bin/activate
pip install .
pip install --no-deps "git+https://github.com/Robbyant/lingbot-map-v2@27cf2bde062058c0dda854016b9b57322b8237d8"
```

`--no-deps` matters: the original package asks for FlashInfer, which needs CUDA and is replaced here.

The weights (4.6 GB) are not part of this repository. The first run downloads them from the authors' page,
[robbyant/lingbot-map-v2-base-streaming](https://huggingface.co/robbyant/lingbot-map-v2-base-streaming), at a fixed
revision and checks their SHA-256. To use a local copy, pass a folder with `model.safetensors`, `config.json` and
`SHA256SUMS` as `--weights`.

## Use

```bash
lingbot-map2-mps --images path/to/frames --output result.npz
```

At least 8 PNG or JPEG frames in natural filename order. The frames are resized and center-cropped to 512 x 288; choose
another size with `--width` and `--height` (multiples of 16).

```python
from pathlib import Path
from lingbot_map2_mps import StreamingModel

model = StreamingModel.from_pretrained()          # or from_pretrained("path/to/weights", dtype="fp16")
result = model.run(sorted(Path("frames").glob("*.png")))
```

| Key | Shape | Meaning |
|---|---|---|
| `poses_c2w` | N, 4, 4 | camera to world; x right, y down, z forward |
| `intrinsics` | N, 3, 3 | in pixels of the resized image |
| `depth` | N, H, W | same unknown scale as the camera positions, not metres |
| `depth_conf` | N, H, W | confidence, 1 or more |
| `keyframes` | K | frames kept as context |
| `names` | N | file names (command line only) |

`StreamingModel.stream(frames, persistent)` yields results frame by frame.

## Measured

One MacBook Pro with Apple M1 Max, PyTorch 2.15.0, other programs running. KITTI odometry, `image_2`, 512 x 288, path error
after Sim(3) alignment (root mean square), computed like in the original benchmark:

| Sequence | Precision | Frames | Keyframes | Path error | Time per frame |
|---|---|---|---|---|---|
| 04 | bf16 | 271 | 271 | 0.42 m | 1.4 s |
| 04 | fp16 | 271 | 271 | 0.40 m | 1.0 s |
| 04 | fp32 | 271 | 271 | 0.40 m | 6.6 s |
| 07 | bf16 | 1101 | 282 | 2.09 m | 1.5 s |

In fp32 the GPU and the CPU agree on the first 40 frames of sequence 04: median depth difference 0.0001 %, camera path
0.0004 % of the distance.

<img src="docs/images/path.svg" width="640" alt="Top view of KITTI sequence 07: the computed camera path lies close to the measured one">

![Three depth maps of a street with parked cars and trees, near parts yellow, far parts dark blue](docs/images/depth.png)

*Depth maps of the same ride.*

The paper lists 1.09 m (sequence 04) and 3.92 m (sequence 07) for *Ours (Online)*. That is **not the same model**: the
[authors' benchmark notes](https://github.com/Robbyant/lingbot-map-v2/blob/27cf2bde062058c0dda854016b9b57322b8237d8/benchmark/README.md)
say that the released weights were trained only in causal mode, while the paper used a jointly trained checkpoint. We
found no values per sequence for the released weights, so our numbers neither confirm nor beat the paper. We have not
compared with the original on an NVIDIA GPU.

## Limits

- Base streaming model only. The variant with later correction (Geometric Context Reconsolidation) from the paper is not
  in the original release and therefore not here.
- At most 1024 keyframes per stream. As in the original, every `ceil(N/320)`-th frame becomes a keyframe.
- No `torch.compile`, no offloading of the context to main memory, no viewer.
- Poses drift on long paths, and depth can be wrong on glass, water, sky and moving objects. Do not use the results
  where safety depends on them.

## Tests

The tests need no weights.

```bash
python -m unittest discover -s tests -v              # context cache, a few seconds
RUN_SLOW=1 python -m unittest discover -s tests -v   # also the whole network against the original code, about 10 GB
```

## License

This port is published under [CC BY-NC 4.0](LICENSE), like the original it is adapted from: copyright 2026 The Robbyant
Team Authors; modifications copyright 2026 LifeGood. [CHANGES.md](CHANGES.md) lists every change. No warranty of any kind.

The original package and the weights contain parts under the DINOv3 License and the FAIR Noncommercial Research License.
These limit use to non-commercial research, development and education, and exclude for example military uses. By
installing them you accept these terms; the texts are in [LICENSES](LICENSES/THIRD_PARTY.md).

The pictures `cover`, `path` and `depth` in `docs/images` were computed from the
[KITTI odometry data](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) by Geiger, Lenz and Urtasun and are therefore
under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). They contain no original KITTI photos.

## Credit

Model, weights and original code: The Robbyant Team, [LingBot-Map 2.0](https://github.com/Robbyant/lingbot-map-v2).
Please cite their paper, not this port. If you publish results, also acknowledge DINOv3 by Meta, as its license requires.

```bibtex
@misc{chen2026reconsolidatablestreaming3dreconstruction,
      title={Reconsolidatable Streaming 3D Reconstruction},
      author={Yihang Chen and Lin-Zhuo Chen and Jian Gao and Jiacheng Dong and Yao Yao and Nan Xue and Xing Zhu and Yujun Shen and Yinghao Xu},
      year={2026},
      eprint={2611.36099},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2611.36099},
}
```
