"""Tight masks for "living room.jpg": blue light next to the cove strip, and only the brightest floor glare.

    python living_mask.py    # writes living_mask_v3.jpg (overlay, no correction)

Polygons are in coordinates of an 1800 px wide copy of the photo.
"""
import cv2
import numpy as np
from PIL import Image

from living_fix import H, HERE, TABLE, W, WHITE, label, poly, smooth
from living_spill import BEAM, FLOOR, RIGHT_PIER, SHELF, WINDOW, blur_inside

# Glowing strip of the cove light and its close surroundings
COVE = [
    [(0, 245), (600, 375), (790, 245), (1330, 0), (1560, 0), (800, 312), (803, 335), (607, 435), (0, 322)],
    [(0, 0), (48, 0), (62, 262), (0, 250)],                      # glow at the left edge
    [(1134, 335), (1702, 178), (1702, 262), (1190, 388), (1134, 385)],  # cove in the window bay
]
B_START, B_FULL = -0.3, -1.1   # LAB b: mask starts / is full (negative = blue)
L_START, L_FULL = 77.0, 82.0   # floor brightness: mask starts / is full
L_PEAK = 85.0                  # a patch without such a bright core is just light wood, not glare


def masks(lab):
    L, _, b = cv2.split(lab)
    guide = L / 100

    white = poly(WHITE, 0.7)
    for part in (WINDOW, SHELF, BEAM, RIGHT_PIER):
        white = white * (1 - poly(part, 0.7))
    inside = (white > 0.6).astype(np.float32)
    zone = np.max([poly(p, 9) for p in COVE], axis=0)
    blue = smooth(-blur_inside(b, inside, 8), -B_START, -B_FULL) * zone * inside
    blue = blue * cv2.GaussianBlur((blur_inside(b, inside, 5) < 0).astype(np.float32), (0, 0), 4)  # only what is blue itself
    cove = cv2.ximgproc.guidedFilter(guide, blue, 12, 1e-2).clip(0, 1) * white

    table = cv2.GaussianBlur(cv2.dilate(poly(TABLE, 0.5), np.ones((7, 7))), (0, 0), 1)
    f = poly(FLOOR, 0.7) * (1 - table)
    inside = (f > 0.6).astype(np.float32)
    low = blur_inside(L, inside, 9)
    bright = smooth(low, L_START, L_FULL) * inside
    n, parts = cv2.connectedComponents((bright > 0.4).astype(np.uint8))
    keep = [i for i in range(1, n) if low[parts == i].max() >= L_PEAK]
    bright = bright * cv2.GaussianBlur(cv2.dilate(np.isin(parts, keep).astype(np.float32), np.ones((25, 25))), (0, 0), 6)
    floor = cv2.ximgproc.guidedFilter(guide, bright, 16, 1e-2).clip(0, 1) * f
    return floor, cove


def main():
    src = np.asarray(Image.open(HERE / "living room.jpg").convert("RGB"))
    small = cv2.resize(src, (W, H), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    floor, cove = masks(lab)
    vis = cv2.cvtColor(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB).astype(np.float32) * 0.8
    for m, c in ((floor, (255, 110, 0)), (cove, (0, 110, 255))):
        vis = vis * (1 - 0.75 * m[..., None]) + 0.75 * m[..., None] * np.array(c, np.float32)
    bar = lambda im, text: np.vstack([label(np.zeros((50, W, 3), np.uint8), text), im])
    vis = bar(np.ascontiguousarray(vis.clip(0, 255).astype(np.uint8)), "Orange: bright floor glare   Blue: cove, b < 0")
    gray = cv2.cvtColor((np.maximum(floor, cove) * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    Image.fromarray(np.hstack([vis, bar(gray, "Mask (white = selected)")])).save(HERE / "living_mask_v3.jpg", quality=93)
    for name, m, i in (("cove", cove, 2), ("floor", floor, 0)):
        s = m > 0.05
        v = cv2.GaussianBlur(lab[..., i], (0, 0), 3)[s]
        print(f"{name}: {m.mean() * 100:.1f}% of photo (weighted), {s.mean() * 100:.1f}% touched; "
              f"{'Lab'[i]} percentiles 5/50/95 {np.percentile(v, [5, 50, 95]).round(1)}; a mean {lab[..., 1][s].mean():.1f}")
        if i == 2:
            print(f"   share with b < 0: {(v < 0).mean() * 100:.1f}%")


if __name__ == "__main__":
    main()
