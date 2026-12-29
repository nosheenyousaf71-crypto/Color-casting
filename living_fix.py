"""Remove local colour casts from "living room.jpg". Only LAB a/b change, only inside soft masks.

    python living_fix.py [--debug DIR]

All polygons are in coordinates of an 1800 px wide copy of the photo.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
W, H = 1800, 1201

# White surfaces: ceiling, cove lights, walls, beam, column with shelf, window wall
WHITE = [(0, 0), (1800, 0), (1800, 806), (1712, 799), (1700, 801), (1700, 788), (1270, 742), (1163, 720), (1134, 727),
         (1134, 369), (1078, 377), (1078, 748), (947, 796), (802, 766), (802, 741), (751, 730), (751, 429),
         (613, 463), (606, 466), (0, 374)]
PASSAGE = [(612, 464), (751, 429), (751, 470), (689, 474), (689, 700), (612, 706)]
TABLE = [(1203, 690), (1240, 676), (1602, 711), (1602, 877), (1572, 877), (1568, 737), (1262, 714), (1262, 787),
         (1241, 787), (1241, 713), (1225, 712), (1225, 809), (1203, 809)]
CABINETS = [(0, 376), (606, 467), (606, 719), (0, 792)]
FLOOR_GLARE = ((672, 800), (75, 105))  # greenish light from the passage on the floor


def smooth(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return (t * t * (3 - 2 * t)).astype(np.float32)


def poly(pts, feather=1.5):
    m = np.zeros((H, W), np.float32)
    cv2.fillPoly(m, [np.array(pts, np.int32)], 1.0)
    return cv2.GaussianBlur(m, (0, 0), feather)


def corrections(lab):
    """Return {name: (mask, delta_a, delta_b)} at working size."""
    a, b = lab[..., 1], lab[..., 2]
    wood = smooth(cv2.GaussianBlur(a, (0, 0), 1.2), 2.5, 4.5)  # wood is clearly red, no wall is
    table = cv2.GaussianBlur(cv2.dilate(poly(TABLE, 0.5), np.ones((5, 5))), (0, 0), 1)
    keep = (1 - wood) * (1 - table)
    glare = np.zeros((H, W), np.float32)
    cv2.ellipse(glare, FLOOR_GLARE[0], FLOOR_GLARE[1], 0, 0, 360, 1.0, -1)
    glare = cv2.GaussianBlur(glare, (0, 0), 18) * (1 - poly(PASSAGE)) * (1 - poly(WHITE)) * (1 - poly(CABINETS))
    white = np.maximum(poly(WHITE), poly(PASSAGE))
    return {
        "white": (0.9 * white * keep, -a, -b),
        "cabinets": (0.85 * poly(CABINETS) * (1 - white), -0.6 * a, np.maximum(-b, 0)),
        "floor glare": (0.9 * glare, np.maximum(0.5 - a, 0), np.zeros_like(b)),
    }


def recolour(src, da, db, dL=0):
    """Add da/db to LAB a/b. L keeps its original value, minus dL where glare is lowered."""
    lab = cv2.cvtColor(src.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    L0 = lab[..., 0] - dL
    lab[..., 0] = L0
    lab[..., 1] += da
    lab[..., 2] += db
    for _ in range(3):
        rgb = np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB), 0, 1)
        lab[..., 0] += L0 - cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab)[..., 0]
    return (np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB), 0, 1) * 255 + 0.5).astype(np.uint8)


def label(im, text):
    cv2.rectangle(im, (0, 0), (24 + 19 * len(text), 50), (0, 0, 0), -1)
    cv2.putText(im, text, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    return im


ZOOMS = [("1 Ceiling + cove", (0, 0, 640, 440)), ("2 Passage wall", (540, 400, 860, 760)),
         ("3 Shelf", (840, 340, 1200, 640)), ("4 Beam + window", (940, 40, 1800, 480)),
         ("5 Dark cabinets", (0, 370, 620, 800))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--debug", type=Path)
    args = ap.parse_args()
    pil = Image.open(HERE / "living room.jpg")
    src = np.asarray(pil.convert("RGB"))
    h, w = src.shape[:2]
    small = cv2.resize(src, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2Lab)
    parts = corrections(lab)
    da = sum(m * x for m, x, _ in parts.values())
    db = sum(m * y for m, _, y in parts.values())
    da, db = (cv2.resize(cv2.GaussianBlur(d.astype(np.float32), (0, 0), 1.2), (w, h),
                         interpolation=cv2.INTER_LINEAR) for d in (da, db))
    res = src.copy()
    for y in range(0, h, 512):
        s = slice(y, y + 512)
        touched = (np.abs(da[s]) + np.abs(db[s])) > 0.05
        res[s] = np.where(touched[..., None], recolour(src[s], da[s], db[s]), src[s])

    exif = {"exif": pil.info["exif"]} if pil.info.get("exif") else {}
    Image.fromarray(res).save(HERE / "living_fixed.png", compress_level=3)
    Image.fromarray(res).save(HERE / "living_fixed.jpg", quality=98, subsampling=0, **exif)
    versions = ((src, "Original"), (res, "Result"))
    size = (1800, round(1800 * h / w))
    pair = [label(cv2.resize(x, size, interpolation=cv2.INTER_AREA), t) for x, t in versions]
    Image.fromarray(np.hstack(pair)).save(HERE / "living_compare.jpg", quality=93)
    rows, k = [], w / W
    for name, (x0, y0, x1, y1) in ZOOMS:
        row = []
        for x, t in versions:
            c = x[round(y0 * k):round(y1 * k), round(x0 * k):round(x1 * k)]
            f = min(1100 / c.shape[1], 800 / c.shape[0])
            c = cv2.resize(c, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            pad = np.full((c.shape[0], 1100, 3), 40, np.uint8)
            pad[:, :c.shape[1]] = c
            row.append(label(pad, f"{name}: {t}"))
        rows.append(np.hstack(row))
    Image.fromarray(np.vstack(rows)).save(HERE / "living_zoom.jpg", quality=93)

    # Report, at full resolution for L
    dmax = 0
    for y in range(0, h, 512):
        L = [cv2.cvtColor(x[y:y + 512].astype(np.float32) / 255, cv2.COLOR_RGB2Lab)[..., 0] for x in (src, res)]
        dmax = max(dmax, float(np.abs(L[0] - L[1]).max()))
    new = cv2.cvtColor(cv2.resize(res, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    print(f"size {src.shape[1::-1]} -> {res.shape[1::-1]}, max L change {dmax:.2f}, "
          f"pixels changed {(res != src).any(-1).mean() * 100:.0f}%")
    for name, (m, _, _) in parts.items():
        s = m > 0.5
        print(f"{name:12s} a/b {lab[s].mean(0)[1:].round(1)} -> {new[s].mean(0)[1:].round(1)}, "
              f"mean chroma {np.hypot(*lab[s].T[1:]).mean():.1f} -> {np.hypot(*new[s].T[1:]).mean():.1f}")
    if args.debug:
        vis = (small * 110).astype(np.uint8)
        for (m, _, _), c in zip(parts.values(), [(0, 255, 0), (255, 0, 255), (255, 160, 0)]):
            vis = (vis + m[..., None] * np.array(c) * 0.5).clip(0, 255).astype(np.uint8)
        Image.fromarray(vis).save(args.debug / "lmask.jpg")


if __name__ == "__main__":
    main()
