"""Living room, step 5 (on top of living_fixed_v4.png): flare on the cabinet, even cove lines, remaining casts.

    python living_final5.py    # writes living_fixed_v5.png/.jpg, living_compare_v5.jpg, living_zoom_v5.jpg

Coordinates are those of an 1800 px wide copy of the photo.
"""
import cv2
import numpy as np
from PIL import Image

from living_fix import H, HERE, TABLE, W, corrections, label, poly, recolour, smooth
from living_glow import CEILING, FACES, K, fill
from living_spill import FLOOR, blur_inside

FLARE = [(0, 425), (30, 428), (62, 465), (82, 515), (82, 548), (55, 562), (30, 545), (0, 500)]
BLIND = [(1163, 402), (1700, 297), (1700, 654), (1163, 645)]
WOOD = (5.2, 11.5)                       # one light brown for the whole floor
FACE_L = (83, 83, 90, 88)                # even brightness of the cove faces
TOP = [[(0, 272), (200, 316), (400, 362), (605, 402)], [(605, 402), (800, 318)], [(800, 266), (900, 217), (1310, 0)],
       [(1134, 341), (1702, 192)]]       # light line at the ceiling, per face
BOTTOM = [[(0, 314), (605, 433)], [(605, 433), (800, 363)], [(800, 316), (1500, 0)], [(1155, 378), (1702, 254)]]


def distance(lines):
    m = np.ones((H, W), np.uint8)
    for pts in lines:
        cv2.polylines(m, [np.array(pts, np.int32)], False, 0, 1)
    return cv2.distanceTransform(m, cv2.DIST_L2, 5)


def over(L, cap, soft=1.5):
    """How far L is above cap, with a soft knee."""
    return soft * np.logaddexp(0, (L - cap) / soft).astype(np.float32) - soft * np.log(2) * np.exp(-np.abs(L - cap) / soft)


def flare(lab):
    """Difference between the flare and a smooth surface fitted to the door around it."""
    m = fill(FLARE, 5)
    y, x = np.mgrid[395:680, 0:112].astype(np.float32)
    s = np.s_[395:680, 0:112]
    u, v = x / 112, (y - 395) / 285
    A = np.stack([np.ones_like(u), u, v, u * u, u * v, v * v, v ** 3], -1)
    ok = (m[s] < 0.01) & (y > 400 + 0.16 * x)
    low = cv2.GaussianBlur(lab, (0, 0), 1.6)
    d = np.zeros_like(lab)
    for i in range(3):
        c = np.linalg.lstsq(A[ok], low[s][..., i][ok], rcond=None)[0]
        d[s][..., i] = (A @ c - low[s][..., i]) * m[s]
    return d


def main():
    pil = Image.open(HERE / "living room.jpg")
    prev = np.asarray(Image.open(HERE / "living_fixed_v4.png").convert("RGB"))
    h, w = prev.shape[:2]
    small = cv2.resize(prev, (W, H), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    L = cv2.GaussianBlur(lab[..., 0], (0, 0), 1.0)

    # 1 flare on the first cabinet
    fl = flare(lab)
    base = lab + fl

    # 2 cove lines: same width everywhere, no bright wedges in the corners
    ceil = fill(CEILING)
    d = distance(TOP[:3])
    side = np.arange(W, dtype=np.float32)[None].repeat(H, 0)          # glow at the left border
    clean = (ceil * (d > 80) * (side > 90)).astype(np.float64)
    bg = (cv2.GaussianBlur(L * clean, (0, 0), 45) / np.maximum(cv2.GaussianBlur(clean, (0, 0), 45), 1e-12)).astype(np.float32)
    cap = bg + 1.5 + (97 - bg) * np.exp(-np.maximum(d - 7, 0) / 9)
    near = ceil * (1 - smooth(np.minimum(d, side), 60, 85))
    dL = near * np.maximum(over(L, cap), 0)
    for (pts, _), level, top, bottom in zip(FACES, FACE_L, TOP, BOTTOM):
        dd = distance([top, bottom])
        cap = level + (97 - level) * np.exp(-np.maximum(dd - 4, 0) / 4)
        dL = np.where(ceil > 0, dL, np.maximum(dL, fill(pts) * np.maximum(over(L, cap), 0)))
    dL = cv2.GaussianBlur(dL.astype(np.float32), (0, 0), 1.2)

    # 3 window blind: sun patches a little softer
    dL += 0.35 * poly(BLIND, 1.5) * np.maximum(cv2.GaussianBlur(lab[..., 0], (0, 0), 1.0) - 88, 0)

    # 4 remaining casts: white surfaces and black cabinets neutral, one brown for the floor
    da, db = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
    parts = corrections(base)
    for name in ("white", "cabinets"):
        m, x, y = parts[name]
        da, db = da + m * x, db + m * y
    table = cv2.GaussianBlur(cv2.dilate(poly(TABLE, 0.5), np.ones((7, 7))), (0, 0), 1)
    f = poly(FLOOR, 0.7) * (1 - table)
    inside = (f > 0.6).astype(np.float32)
    da += 0.65 * f * (WOOD[0] - blur_inside(lab[..., 1], inside, 22))
    db += 0.65 * f * (WOOD[1] - blur_inside(lab[..., 2], inside, 22))
    dL, da, db = dL - fl[..., 0], da + fl[..., 1], db + fl[..., 2]

    up = lambda x: cv2.resize(x.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    dL, da, db = up(dL), up(da), up(db)
    res = prev.copy()
    for y in range(0, h, 512):
        s = slice(y, y + 512)
        t = np.abs(dL[s]) + np.abs(da[s]) + np.abs(db[s]) > 0.05
        res[s] = np.where(t[..., None], recolour(prev[s], da[s], db[s], dL[s]), prev[s])

    exif = {"exif": pil.info["exif"]} if pil.info.get("exif") else {}
    Image.fromarray(res).save(HERE / "living_fixed_v5.png", compress_level=1)
    Image.fromarray(res).save(HERE / "living_fixed_v5.jpg", quality=98, subsampling=0, **exif)
    versions = ((prev, "Previous"), (res, "New"))
    pair = [label(cv2.resize(x, (W, H), interpolation=cv2.INTER_AREA), t) for x, t in versions]
    Image.fromarray(np.hstack(pair)).save(HERE / "living_compare_v5.jpg", quality=93)
    rows = []
    for name, (a, b, c, e) in (("Black cabinet", (0, 370, 420, 640)), ("Cove, left", (0, 180, 820, 470)),
                               ("Cove, right", (640, 0, 1560, 380)), ("Window + shelf", (940, 180, 1720, 820)),
                               ("Passage", (590, 410, 960, 740))):
        rows.append(np.hstack([label(cv2.resize(x[round(b * K):round(e * K), round(a * K):round(c * K)],
                    (1100, round(1100 * (e - b) / (c - a))), interpolation=cv2.INTER_AREA), f"{name}: {t}") for x, t in versions]))
    Image.fromarray(np.vstack(rows)).save(HERE / "living_zoom_v5.jpg", quality=93)

    new = cv2.cvtColor(cv2.resize(res, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    print("size", res.shape[1::-1], "bench changed", int((np.abs(new - lab).max(-1)[poly(TABLE, .3) > .99] > 0.3).sum()))
    for name, (x, y) in {"flare": (45, 495), "door beside": (95, 495), "blind sun": (1230, 560), "blind shade": (1330, 560),
                         "shelf": (1060, 600), "beam": (1300, 220), "passage wall": (640, 560), "ceiling": (400, 200),
                         "cabinet": (300, 550), "floor left": (300, 1000), "floor window": (1200, 1000)}.items():
        p = np.s_[y - 5:y + 6, x - 5:x + 6]
        print(f"{name}: {lab[p].mean((0, 1)).round(1)} -> {new[p].mean((0, 1)).round(1)}")


if __name__ == "__main__":
    main()
