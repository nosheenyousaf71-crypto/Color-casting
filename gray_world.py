"""Gray World white balance with partial strength and warm-light protection.

    python gray_world.py "room 1.jpg" "room 2.jpg" --strength 0.3 0.5 0.7
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def gray_world(rgb, strength):
    """rgb: float32 HxWx3 in 0..255. Returns a uint8 image."""
    mean = rgb.reshape(-1, 3).mean(0, dtype=np.float64)
    gains = mean.mean() / mean
    cooling = np.float32(np.log(gains[2] / gains[0]))  # > 0: the correction cools the image
    protect = cooling > 0.02

    t = np.full(rgb.shape[:2], strength, np.float32)
    if protect:
        # Warm pixels stop at R == B, so they never flip to blue. Cool pixels are left alone.
        log = np.log(np.maximum(rgb, 1))
        t = np.clip((log[..., 0] - log[..., 2]) / cooling, 0, strength)
    out = rgb * np.exp(t[..., None] * np.log(gains).astype(np.float32))
    if protect:
        # Blown highlights: raise red to green so they turn white, not mint.
        w = np.clip((np.minimum(rgb[..., 0], rgb[..., 1]) - 215) / 35, 0, 1)
        out[..., 0] += w * np.maximum(out[..., 1] - out[..., 0], 0)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--strength", nargs="+", type=float, default=[0.3, 0.5, 0.7])
    ap.add_argument("--out", type=Path, default=Path("."))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    for path in args.images:
        im = Image.open(path)
        exif = {"exif": im.info["exif"]} if im.info.get("exif") else {}
        rgb = np.asarray(im.convert("RGB")).astype(np.float32)
        for s in args.strength:
            name = f"{path.stem.replace(' ', '')}_s{round(s * 10):02d}.jpg"
            Image.fromarray(gray_world(rgb, s)).save(args.out / name, quality=95, subsampling=0, **exif)
            print(name)


if __name__ == "__main__":
    main()
