"""Remove only the spilled light in "living room.jpg": window glare on the floor, cove light on wall and ceiling.

    python living_spill.py --mask-only   # writes living_mask_v2.jpg
    python living_spill.py               # mask, result, side by side and zoom

Polygons are in coordinates of an 1800 px wide copy of the photo.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from living_fix import H, HERE, TABLE, W, WHITE, label, poly, recolour, smooth

FLOOR = [(0, 796), (606, 724), (751, 727), (751, 756), (801, 768), (801, 797), (947, 833), (1078, 784), (1134, 758),
         (1162, 748), (1270, 767), (1700, 811), (1700, 912), (1711, 935), (1711, 1053), (1730, 1053), (1800, 1086),
         (1800, 1201), (0, 1201)]
WINDOW = [(1134, 385), (1190, 392), (1702, 292), (1702, 810), (1134, 760)]  # window and its wall: not touched
SHELF = [(947, 325), (1078, 350), (1078, 790), (947, 832)]
BEAM = [(947, 325), (1757, 46), (1702, 183), (1030, 359)]         # warm underside of the beam: not touched
RIGHT_PIER = [(1702, 183), (1757, 46), (1800, 30), (1800, 810), (1702, 810)]
WOOD_AB = (5.0, 14.0)  # light brown; a little less red than the clean floor (7, 13), as bright wood turns pink easily


def blur_inside(x, inside, sigma):
    return cv2.GaussianBlur(x * inside, (0, 0), sigma) / (cv2.GaussianBlur(inside, (0, 0), sigma) + 1e-3)


def masks(lab):
    L, a, b = cv2.split(lab)
    table = cv2.GaussianBlur(cv2.dilate(poly(TABLE, 0.5), np.ones((7, 7))), (0, 0), 1)
    f = poly(FLOOR, 0.7) * (1 - table)
    inside = (f > 0.6).astype(np.float32)
    low = [blur_inside(c, inside, 20) for c in (L, a, b)]
    # Glare = the wood is washed out (little yellow left) and bright
    floor = f * (1 - smooth(low[2], 8.0, 12.5)) * smooth(low[0], 58, 72)
    # Fade in below the passage, where the floor meets the sunlit tiles
    y = np.arange(H, dtype=np.float32)[:, None]
    x = np.arange(W, dtype=np.float32)[None]
    floor = floor * (1 - (1 - smooth(y, 724, 775)) * (x < 780))
    fine = [blur_inside(c, inside, 9) for c in (a, b)]  # follows the streaks of the glare
    low = [low[0], *fine]
    # One even area (ceiling, cove, the walls it lights), so no patches; warm surfaces are left out
    cove = poly(WHITE)
    for part, feather in ((WINDOW, 3), (SHELF, 2), (BEAM, 1.5), (RIGHT_PIER, 1.5)):
        cove = cove * (1 - poly(part, feather))
    return floor, cove, low


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mask-only", action="store_true")
    args = ap.parse_args()
    pil = Image.open(HERE / "living room.jpg")
    src = np.asarray(pil.convert("RGB"))
    h, w = src.shape[:2]
    small = cv2.resize(src, (W, H), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    floor, cove, low = masks(lab)

    vis = small.astype(np.float32) * 0.55
    for m, c in ((floor, (255, 120, 0)), (cove, (0, 170, 255))):
        vis = vis * (1 - 0.55 * m[..., None]) + 0.55 * m[..., None] * np.array(c, np.float32)
    vis = label(np.ascontiguousarray(vis.clip(0, 255).astype(np.uint8)), "Orange: floor glare   Blue: cove light spill")
    gray = cv2.cvtColor((np.maximum(floor, cove) * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    Image.fromarray(np.hstack([vis, label(gray, "Mask (white = corrected)")])).save(HERE / "living_mask_v2.jpg", quality=92)
    print(f"mask share of photo: floor {floor.mean() * 100:.1f}%, cove {cove.mean() * 100:.1f}%")
    if args.mask_only:
        return

    # Floor: move only the smooth part of the colour to brown, so the grain keeps its own variation
    da = 0.9 * floor * (WOOD_AB[0] - low[1]) - 0.92 * cove * lab[..., 1]
    db = 0.9 * floor * (WOOD_AB[1] - low[2]) - 0.92 * cove * lab[..., 2]
    dL = 0.5 * floor * np.maximum(low[0] - 68, 0)  # softer glare; smooth as well, so texture stays
    up = lambda d: cv2.resize(cv2.GaussianBlur(d.astype(np.float32), (0, 0), 1.2), (w, h), interpolation=cv2.INTER_LINEAR)
    da, db, dL = up(da), up(db), up(dL)
    res = src.copy()
    for y in range(0, h, 512):
        s = slice(y, y + 512)
        touched = (np.abs(da[s]) + np.abs(db[s]) + dL[s]) > 0.05
        res[s] = np.where(touched[..., None], recolour(src[s], da[s], db[s], dL[s]), src[s])

    exif = {"exif": pil.info["exif"]} if pil.info.get("exif") else {}
    Image.fromarray(res).save(HERE / "living_fixed_v2.png", compress_level=3)
    Image.fromarray(res).save(HERE / "living_fixed_v2.jpg", quality=98, subsampling=0, **exif)
    versions = ((src, "Original"), (res, "Result"))
    pair = [label(cv2.resize(x, (W, H), interpolation=cv2.INTER_AREA), t) for x, t in versions]
    Image.fromarray(np.hstack(pair)).save(HERE / "living_compare_v2.jpg", quality=93)
    rows, k = [], w / W
    for name, (x0, y0, x1, y1) in (("Floor by the window", (1000, 740, 1720, 1190)), ("Floor by the passage", (520, 690, 1000, 990)),
                                   ("Ceiling + cove", (0, 0, 640, 440)), ("Cove corner", (480, 180, 980, 480))):
        row = [label(cv2.resize(x[round(y0 * k):round(y1 * k), round(x0 * k):round(x1 * k)],
                                (1100, round(1100 * (y1 - y0) / (x1 - x0))), interpolation=cv2.INTER_AREA), f"{name}: {t}")
               for x, t in versions]
        rows.append(np.hstack(row))
    Image.fromarray(np.vstack(rows)).save(HERE / "living_zoom_v2.jpg", quality=93)

    new = cv2.cvtColor(cv2.resize(res, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    for name, m in (("floor", floor), ("cove", cove)):
        s = m > 0.5
        print(f"{name}: L/a/b {lab[s].mean(0).round(1)} -> {new[s].mean(0).round(1)}")
    diff = (cv2.resize((res != src).any(-1).astype(np.uint8), (W, H), interpolation=cv2.INTER_AREA) > 0)
    for name, pts in (("cabinets", [(3, 385), (598, 473), (598, 712), (3, 784)]), ("window", [(1195, 410), (1690, 310), (1690, 640), (1195, 640)]),
                      ("bench", TABLE)):
        print(f"changed pixels in {name}: {int(diff[poly(pts, 0.3) > 0.95].sum())}")
    print("size", src.shape[1::-1], res.shape[1::-1])


if __name__ == "__main__":
    main()
