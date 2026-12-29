"""Correct "living room.jpg" only inside the approved masks of living_mask.py.

    python living_final.py    # writes living_fixed_v3.png/.jpg, living_compare_v3.jpg, living_zoom_v3.jpg

Cove light: only LAB b goes to neutral. Floor glare: smooth part of L comes down, a/b go to the colour of
the wood around the patch. Pixels outside the masks are copied from the original.
"""
import cv2
import numpy as np
from PIL import Image

from living_fix import H, HERE, TABLE, W, label, poly, recolour
from living_mask import masks
from living_spill import FLOOR, blur_inside

LOWER = 0.6      # share of the extra brightness removed in the glare
COLOUR = 0.9     # share of the way to the target colour


def main():
    pil = Image.open(HERE / "living room.jpg")
    src = np.asarray(pil.convert("RGB"))
    h, w = src.shape[:2]
    small = cv2.resize(src, (W, H), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    floor, cove = (np.where(m < 0.02, 0, m).astype(np.float32) for m in masks(lab))

    # Wood around each patch: floor within ~60 px of the mask, but outside it
    wood = (poly(FLOOR, 0.7) > 0.95) & (cv2.dilate(poly(TABLE, 0.5), np.ones((9, 9))) < 0.05)
    ring = wood & (cv2.dilate(floor, np.ones((121, 121))) > 0.3) & (floor == 0)
    L0, a0, b0 = np.median(lab[ring], axis=0)
    print(f"wood around the glare: L/a/b {L0:.1f} {a0:.1f} {b0:.1f}")
    a0, b0 = a0 - 1.3, b0 + 1.6  # the patch stays lighter than that wood, and light wood with the same a looks pink

    inside = wood.astype(np.float32)
    low = [blur_inside(lab[..., i], inside, s) for i, s in ((0, 14), (1, 4), (2, 4))]
    b_cove = cv2.GaussianBlur(lab[..., 2], (0, 0), 1.5)
    up = lambda d: cv2.resize(d.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    da = up(COLOUR * floor * (a0 - low[1]))
    db = up(COLOUR * floor * (b0 - low[2]) - 0.95 * cove * b_cove)
    dL = up(LOWER * floor * np.maximum(low[0] - L0, 0))
    m = up(np.maximum(floor, cove))
    res = src.copy()
    for y in range(0, h, 512):
        s = slice(y, y + 512)
        res[s] = np.where(m[s][..., None] > 0, recolour(src[s], da[s], db[s], dL[s]), src[s])

    exif = {"exif": pil.info["exif"]} if pil.info.get("exif") else {}
    Image.fromarray(res).save(HERE / "living_fixed_v3.png", compress_level=3)
    Image.fromarray(res).save(HERE / "living_fixed_v3.jpg", quality=98, subsampling=0, **exif)
    versions = ((src, "Original"), (res, "Result"))
    pair = [label(cv2.resize(x, (W, H), interpolation=cv2.INTER_AREA), t) for x, t in versions]
    Image.fromarray(np.hstack(pair)).save(HERE / "living_compare_v3.jpg", quality=93)
    rows, k = [], w / W
    for name, (x0, y0, x1, y1) in (("Cove, left", (0, 200, 640, 460)), ("Cove, right", (640, 0, 1560, 360)),
                                   ("Floor by the window", (1020, 760, 1560, 1200)), ("Floor by the passage", (560, 690, 860, 900))):
        rows.append(np.hstack([label(cv2.resize(
            x[round(y0 * k):round(y1 * k), round(x0 * k):round(x1 * k)],
            (1100, round(1100 * (y1 - y0) / (x1 - x0))), interpolation=cv2.INTER_AREA), f"{name}: {t}") for x, t in versions]))
    Image.fromarray(np.vstack(rows)).save(HERE / "living_zoom_v3.jpg", quality=93)

    # Checks on the saved file
    saved = np.asarray(Image.open(HERE / "living_fixed_v3.png"))
    changed = (saved != src).any(-1)
    print(f"size {src.shape[1::-1]} -> {saved.shape[1::-1]}; changed {changed.mean() * 100:.1f}% of pixels, "
          f"outside the masks: {int((changed & (m <= 0)).sum())}")
    new = cv2.cvtColor(cv2.resize(saved, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    for name, q in (("cove", cove), ("floor", floor)):
        s = q > 0.5
        print(f"{name}: L/a/b {lab[s].mean(0).round(2)} -> {new[s].mean(0).round(2)}, "
              f"max L change {np.abs(new - lab)[..., 0][q > 0].max():.2f}")
    s = floor > 0.8
    detail = lambda x: (x - cv2.GaussianBlur(x, (0, 0), 6))[s].std()
    print(f"floor texture (fine L contrast): {detail(lab[..., 0]):.2f} -> {detail(new[..., 0]):.2f}")


if __name__ == "__main__":
    main()
