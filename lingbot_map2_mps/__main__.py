# Copyright 2026 LifeGood. Licensed under CC BY-NC 4.0, see LICENSE.

"""Image folder in, one .npz with cameras and depth maps out."""

import argparse
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(prog="lingbot-map2-mps", description=__doc__)
    parser.add_argument("--images", required=True, help="folder with PNG/JPEG frames, natural filename order")
    parser.add_argument("--output", required=True, help="new .npz file")
    parser.add_argument("--weights", help="folder with model.safetensors, config.json and SHA256SUMS "
                        "(default: download from the authors' Hugging Face repository)")
    parser.add_argument("--device", default="mps", choices=["mps", "cpu"])
    parser.add_argument("--dtype", default="bf16", choices=["fp16", "bf16", "fp32"])
    parser.add_argument("--width", type=int, help="multiple of 16 (default 512)")
    parser.add_argument("--height", type=int, help="multiple of 16 (default 288)")
    parser.add_argument("--keyframe-interval", type=int, help="default: ceil(N/320), as in the original")
    args = parser.parse_args(argv)
    output = Path(args.output)
    if output.suffix != ".npz" or output.exists():
        parser.error("--output must be a new .npz file")

    import numpy as np
    from lingbot_map2.utils.load_fn import image_paths
    from .model import StreamingModel

    paths = image_paths(args.images, None)
    model = StreamingModel.from_pretrained(args.weights, device=args.device, dtype=args.dtype)
    result = model.run(
        paths, width=args.width, height=args.height, keyframe_interval=args.keyframe_interval,
        progress=lambda done, total: print(f"\r{done}/{total}", end="", flush=True))
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, names=np.asarray([p.name for p in paths]), **result)
    print(f"\n{result['seconds_per_frame']:.2f} s per frame, saved {output}")


if __name__ == "__main__":
    main()
