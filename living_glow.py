"""Living room, step 4 (on top of living_fixed_v3.png): less glow round the cove light, no glare at the passage.

    python living_glow.py    # writes living_fixed_v4.png/.jpg, living_compare_v4.jpg, living_zoom_v4.jpg

Coordinates are those of an 1800 px wide copy of the photo.
"""
import cv2
import numpy as np
from PIL import Image

from living_fix import H, HERE, W, label, recolour, smooth

K = 7360 / W
CEILING = [(0, 0), (1310, 0), (900, 217), (800, 266), (800, 318), (605, 402), (400, 362), (200, 316), (0, 272)]
FACES = [  # vertical face of the cove, and how bright it would be with little glow
    ([(0, 272), (200, 316), (400, 362), (605, 402), (605, 433), (0, 314)], 79),
    ([(605, 402), (800, 318), (800, 363), (605, 433)], 79),
    ([(800, 266), (900, 217), (1310, 0), (1500, 0), (800, 316)], 85),
    ([(1134, 335), (1702, 185), (1702, 254), (1155, 378), (1134, 378)], 84),
]
WALL = [(0, 314), (605, 433), (800, 363), (800, 420), (751, 427), (613, 461), (606, 464), (0, 372)]  # lit wall below the strip
KEEP = 0.35       # share of the glow that stays; the light line itself keeps its full brightness
LINE_L = 94.0     # brightness of the light line

# Floor in front of the passage: real edge of the wood, and where the glare ends
EDGE = [(560, 725), (606, 722.3), (613, 722.3), (633, 720.2), (660, 719.6), (706, 719.6), (712, 719.6), (730, 720.4), (749.4, 724.2),
        (749.4, 751.5), (801, 762.5), (801, 795), (900, 818), (900, 1100), (560, 1100)]
GLARE = [(606, 690), (775, 690), (775, 775), (735, 830), (705, 880), (700, 965), (606, 965)]


def fill(pts, feather=0.0, scale=1.0, size=(H, W), origin=(0, 0)):
    m = np.zeros(size, np.float32)
    p = (np.array(pts, np.float64) - origin) * scale
    cv2.fillPoly(m, [np.round(p * 16).astype(np.int32)], 1.0, cv2.LINE_8, 4)
    return cv2.GaussianBlur(m, (0, 0), feather) if feather else m


def cove_deltas(lab):
    """dL, da, db at working size and the mask they live in."""
    low = cv2.GaussianBlur(lab, (0, 0), 1.0)
    L = low[..., 0]
    ceil = fill(CEILING)
    # Distance to the light: the ceiling edge along the strip, and the left border of the photo
    line = np.ones((H, W), np.uint8)
    pts = np.array(CEILING[1:] + [(0, 0)], np.int32)
    cv2.polylines(line, [pts], False, 0, 1)
    dist = cv2.distanceTransform(line, cv2.DIST_L2, 5)
    clean = ceil * (dist > 85)
    bg, weight = (cv2.GaussianBlur(x, (0, 0), 45) for x in ((L * clean).astype(np.float64), clean.astype(np.float64)))
    bg = (bg / np.maximum(weight, 1e-12)).astype(np.float32)
    zone = ceil * (1 - smooth(dist, 55, 85))

    def less(base):
        e = np.maximum(L - base, 0)
        q = np.clip(e / np.maximum(LINE_L - base, 1), 0, 1)
        return e * (1 - KEEP) * (1 - q ** 4)

    dL = zone * less(bg)
    # Colour fades out over a wide band, so the white strip does not look tinted against the ceiling
    m = ceil * (1 - smooth(dist, 10, 190))
    strip = np.maximum(fill(FACES[0][0]), fill(FACES[1][0]))
    below = cv2.distanceTransform((strip == 0).astype(np.uint8), cv2.DIST_L2, 5)
    m = np.maximum(m, fill(WALL) * (1 - smooth(below, 5, 75)))
    for pts, base in FACES:
        f = fill(pts)
        dL += f * less(np.float32(base)) * (1 - ceil)
        m = np.maximum(m, f)
    dL, m = (cv2.GaussianBlur(x.astype(np.float32), (0, 0), 1.0) for x in (dL, m))
    return dL, -0.8 * m * low[..., 1], -0.8 * m * low[..., 2], m


def passage(orig, now):
    """Replace the smooth light on the floor by that of the wood on both sides; the grain stays. Full size."""
    x0, y0, x1, y1 = 560, 700, 860, 1010
    X0, Y0, X1, Y1 = (round(v * K) for v in (x0, y0, x1, y1))
    lab = cv2.cvtColor(orig[Y0:Y1, X0:X1].astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    h, w = lab.shape[:2]
    wood = fill(EDGE, 0, K, (h, w), (x0, y0))
    norm = lambda x, sx, sy: cv2.GaussianBlur(x * wood, (0, 0), sigmaX=sx * K, sigmaY=sy * K) / \
        np.maximum(cv2.GaussianBlur(wood, (0, 0), sigmaX=sx * K, sigmaY=sy * K), 1e-3)
    low = np.dstack([norm(lab[..., i], 3, 7) for i in range(3)])
    low += np.dstack([norm(lab[..., i] - low[..., i], 1.0, 9) for i in range(3)])  # thin upright streaks
    ys, xs = np.arange(h) / K + y0, np.arange(w) / K + x0

    # Wood on the left and on the right of the glare, row by row
    def side(a, b, first):
        c = lab[:, round((a - x0) * K):round((b - x0) * K)]
        r = np.median(c, axis=1)
        i = int((first - y0) * K)
        r[:i] = r[i:i + int(12 * K)].mean(0)
        return cv2.GaussianBlur(
            r.astype(np.float32).reshape(h, 1, 3), (0, 0), sigmaX=1e-3, sigmaY=14 * K, borderType=cv2.BORDER_REPLICATE)
    left, right = side(568, 598, 728), side(765, 798, 768)
    right[..., 1] = np.maximum(right[..., 1], 4.5)
    right[..., 2] = np.maximum(right[..., 2], 10.0)
    t = smooth(xs, 600, 765)[None, :, None]
    target = left * (1 - t) + right * t

    # Glare flattens the grain: bring its contrast back to that of the wood beside it
    res = lab - low
    std = np.sqrt(norm(res[..., 0] ** 2, 6, 6))
    ref = np.median(std[(wood > 0) & (xs[None] < 598) & (ys[:, None] > 735)])
    gain = np.clip(ref / np.maximum(std, 0.3), 1, 2.2)
    grain = res * np.dstack([gain, np.ones_like(gain), np.ones_like(gain)])
    # Burnt-out spot at the threshold holds no grain at all: borrow it from the same boards 26 px to the right
    spot = fill([(631, 716), (661, 716), (661, 742), (631, 742)], 2.5 * K, K, (h, w), (x0, y0))
    empty = (spot * (1 - smooth(std / ref, 0.45, 0.8)))[..., None]
    grain = grain * (1 - empty) + np.roll(grain, -round(26 * K), axis=1) * empty
    print(f"borrowed grain: {(empty > 0.3).sum() / (K * K * W * H) * 100:.3f}% of the photo")
    new = target + grain
    rgb = np.clip(cv2.cvtColor(new.astype(np.float32), cv2.COLOR_Lab2RGB), 0, 1) * 255
    m = fill(GLARE, 9 * K, K, (h, w), (x0, y0)) * cv2.GaussianBlur(wood, (0, 0), 0.45 * K)
    m[m < 0.01] = 0
    old = now[Y0:Y1, X0:X1]
    now[Y0:Y1, X0:X1] = np.where(m[..., None] > 0, old * (1 - m[..., None]) + rgb * m[..., None] + 0.5, old).astype(np.uint8)
    full = np.zeros((now.shape[0], now.shape[1]), np.float32)
    full[Y0:Y1, X0:X1] = m
    print(f"wood target at y 740: left {left[int(40 * K), 0].round(1)}, right {right[int(40 * K), 0].round(1)}")
    return full


def main():
    pil = Image.open(HERE / "living room.jpg")
    orig = np.asarray(pil.convert("RGB"))
    prev = np.asarray(Image.open(HERE / "living_fixed_v3.png").convert("RGB"))
    h, w = prev.shape[:2]
    small = cv2.resize(prev, (W, H), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    up = lambda d: cv2.resize(d.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    dL, da, db, m = cove_deltas(lab)
    touched_small = np.where(np.maximum(m, dL / 5) > 0.01, 1, 0).astype(np.float32)
    dL, da, db = up(dL), up(da), up(db)
    touched = cv2.resize(touched_small, (w, h), interpolation=cv2.INTER_NEAREST) > 0
    res = prev.copy()
    for y in range(0, round(480 * K), 512):
        s = slice(y, y + 512)
        res[s] = np.where(touched[s][..., None], recolour(prev[s], da[s], db[s], dL[s]), prev[s])
    fm = passage(orig, res)
    touched |= fm > 0

    exif = {"exif": pil.info["exif"]} if pil.info.get("exif") else {}
    Image.fromarray(res).save(HERE / "living_fixed_v4.png", compress_level=3)
    Image.fromarray(res).save(HERE / "living_fixed_v4.jpg", quality=98, subsampling=0, **exif)
    versions = ((prev, "Previous"), (res, "New"))
    pair = [label(cv2.resize(x, (W, H), interpolation=cv2.INTER_AREA), t) for x, t in versions]
    Image.fromarray(np.hstack(pair)).save(HERE / "living_compare_v4.jpg", quality=93)
    rows = []
    for name, (a, b, c, d) in (("Cove, left", (0, 180, 640, 460)), ("Cove, right", (640, 0, 1560, 380)),
                               ("Cove by the window", (1100, 150, 1740, 420)), ("Floor by the passage", (560, 690, 860, 900)),
                               ("Floor, wider", (400, 690, 1000, 1080)), ("Doorway edge", (590, 700, 770, 770))):
        rows.append(np.hstack([label(cv2.resize(x[round(b * K):round(d * K), round(a * K):round(c * K)],
                    (1100, round(1100 * (d - b) / (c - a))), interpolation=cv2.INTER_AREA), f"{name}: {t}") for x, t in versions]))
    Image.fromarray(np.vstack(rows)).save(HERE / "living_zoom_v4.jpg", quality=93)

    saved = np.asarray(Image.open(HERE / "living_fixed_v4.png"))
    changed = (saved != prev).any(-1)
    print(f"size {saved.shape[1::-1]}; changed {changed.mean() * 100:.1f}%, outside the two areas {int((changed & ~touched).sum())}")
    new = cv2.cvtColor(cv2.resize(saved, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    for name, (x, y) in {"line left": (400, 362), "face left": (400, 377), "halo left": (400, 345), "left edge": (15, 150),
                         "line right": (1100, 108), "halo right": (1100, 75), "face right": (1100, 145)}.items():
        p = np.s_[y - 2:y + 3, x - 2:x + 3]
        print(f"{name}: {lab[p].mean((0, 1)).round(1)} -> {new[p].mean((0, 1)).round(1)}")


if __name__ == "__main__":
    main()
