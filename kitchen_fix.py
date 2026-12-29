"""Remove local colour casts from kitchen.jpeg. Only LAB a/b change, only inside soft masks.

    python kitchen_fix.py [--debug DIR]

All polygons are in coordinates of a 2347 px wide copy of the photo.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
W, H = 2347, 1568

PANEL = [(0, 1026), (116, 1062), (155, 1072), (256, 1110), (668, 1040), (668, 1076), (301, 1143), (301, 1568), (0, 1568)]
PLANT = [(0, 1235), (150, 1290), (262, 1420), (262, 1568), (0, 1568)]
CABINET = [(301, 1143), (668, 1076), (668, 1568), (301, 1568)]
UPPER = [(0, 0), (880, 0), (1397, 303), (1510, 385), (1627, 466), (1716, 492), (1882, 478), (1888, 522),
         (1884, 712), (1437, 700), (1437, 575), (1390, 572), (1390, 684), (752, 612), (0, 550)]
CEILING = [(880, 0), (2347, 0), (2347, 40), (2283, 190), (2283, 495), (1888, 522), (1882, 478), (1716, 492),
           (1627, 466), (1510, 385), (1397, 303)]
FLOOR = [(1690, 1057), (2285, 1127), (2283, 1282), (2347, 1481), (2347, 1568), (985, 1568), (1500, 1212), (1625, 1105)]
WINDOW_WALL = [(1886, 527), (2282, 496), (2285, 822), (1886, 830)]  # tiles, window frame, steel cylinder
PANES = [[(1929, 584), (2074, 573), (2074, 764), (1930, 764)],     # view outside: never changed
         [(2092, 571), (2255, 559), (2255, 634), (2224, 636), (2224, 764), (2092, 764)]]
CYLINDER = [(2222, 633), (2285, 633), (2285, 800), (2222, 800)]
RIGHT_WALL = [(2347, 40), (2283, 190), (2281, 440), (2285, 800), (2289, 1125), (2289, 1228), (2282, 1232),
              (2282, 1281), (2347, 1480)]
# x0, x1, y0, y1 of lamp reflections on the upper doors; the door is clean at y0 and y1
DOOR_GLARE = [(412, 527, 15, 185), (775, 1002, 200, 345), (1012, 1127, 275, 395), (1133, 1246, 318, 435),
              (1248, 1335, 405, 482), (1341, 1389, 405, 466), (1272, 1335, 490, 574)]
LAMPS = [(1622, 73, 31), (1755, 270, 23), (1830, 380, 19), (2079, 452, 18), (2265, 314, 18)]  # centre, half width
STOVE = [(1515, 866), (1547, 865), (1639, 843), (1641, 856), (1631, 860), (1631, 905), (1652, 911), (1653, 921),
         (1632, 932), (1632, 1088), (1631, 1116), (1613, 1130), (1537, 1189), (1518, 1181), (1515, 1150)]
TILES = [[(0, 582), (70, 588), (605, 627), (690, 642), (1040, 670), (1290, 692), (1290, 775), (0, 775)],
         [(1437, 716), (1570, 719), (1884, 724), (1884, 785), (1437, 785)]]  # by the under-cabinet lights
GRATES = [(1308, 845), (1400, 834), (1470, 831), (1560, 832), (1608, 836), (1608, 844), (1550, 857), (1516, 866),
          (1500, 866), (1322, 856)]
KNOBS = [(1534, 884), (1552, 876), (1625, 860), (1645, 866), (1645, 890), (1560, 912), (1534, 908)]
SKYLIGHT = ((1697, 191), (92, 48))   # centre, radii
SKY_REFLECTION = ((1703, 121), (46, 30))  # blue reflection on the ceiling above it
CEILING_AB = (0.0, 0.5)              # the ceiling's own, nearly neutral tone
TILE_SPOT = ((1571, 724), (22, 26))  # violet spot on the tiles under the hood-side cabinet
WOOD_AB = (9.5, 21.0)               # tone the floor glare is moved towards (clean wood is about 11, 24)


def smooth(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return (t * t * (3 - 2 * t)).astype(np.float32)


def poly(pts, feather=1.5):
    m = np.zeros((H, W), np.float32)
    cv2.fillPoly(m, [np.array(pts, np.int32)], 1.0)
    return cv2.GaussianBlur(m, (0, 0), feather)


def ellipse(spec, feather):
    m = np.zeros((H, W), np.float32)
    cv2.ellipse(m, spec[0], spec[1], 0, 0, 360, 1.0, -1)
    return cv2.GaussianBlur(m, (0, 0), feather)


def leaves(lab):
    """Plant pixels, with the glints on the leaves filled in."""
    a, b = (cv2.GaussianBlur(lab[..., i], (0, 0), 1.5) for i in (1, 2))
    green = ((a < -11) & (b > 9)) | ((lab[..., 0] < 45) & (b > -4))
    green = (green & (poly(PLANT, 0.5) > 0.5)).astype(np.uint8)
    green = cv2.morphologyEx(green, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    green = cv2.morphologyEx(green, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    return cv2.GaussianBlur(cv2.dilate(green, np.ones((9, 9), np.uint8)).astype(np.float32), (0, 0), 1.5)


def corrections(lab):
    """Return {name: (mask, delta_a, delta_b)} at working size."""
    L, a, b = cv2.split(lab)
    keep_dark = smooth(cv2.GaussianBlur(L, (0, 0), 1), 30, 48)  # handles and gaps stay as they are
    out = {}

    # 1) panel beside the plant, and the first cabinet
    x = np.arange(W, dtype=np.float32)[None]
    m = 0.92 * poly(PANEL) * (1 - leaves(lab)) * (1 - smooth(x, 420, 660))  # fades out along the counter edge
    out["panel"] = (m, -a, -b)
    m = 0.85 * poly(CABINET) * keep_dark
    out["cabinet"] = (m, -a, np.maximum(-b, 0))

    # 2 + 4) upper cabinets (with the pink spots by the hood) and ceiling: every tint, to one even tone
    not_warm = 1 - smooth(cv2.GaussianBlur(b, (0, 0), 1.5), 5, 9)  # copper, brass, yellow jug
    pull_a, pull_b = -np.maximum(a, 0), np.maximum(-b, 0)
    out["upper"] = (0.95 * poly(UPPER) * keep_dark * not_warm, -a, 0.3 - b)
    sky = ellipse(SKYLIGHT, 5)
    out["ceiling"] = (0.95 * poly(CEILING) * not_warm * (1 - sky), -a, 0.5 - b)
    out["tile spot"] = (0.9 * ellipse(TILE_SPOT, 6) * (1 - poly(UPPER)) * not_warm, pull_a, pull_b)

    # Window wall, frame, cylinder and the wall beside it. Warm reflections in the steel stay.
    glass = np.maximum(poly(PANES[0], 1), poly(PANES[1], 1))
    cyl = poly(CYLINDER)
    m = 0.95 * poly(WINDOW_WALL) * (1 - glass)
    out["window"] = (m * (1 - cyl) * not_warm, -a, -b)
    out["cylinder"] = (m * cyl, -a, np.maximum(-b, 0))
    out["right wall"] = (0.95 * poly(RIGHT_WALL) * (1 - poly(WINDOW_WALL)) * (1 - poly(CEILING)), -a, -b)

    # 3) skylight
    out["skylight"] = (0.95 * sky, -a, -b)

    # 5) floor glare: shift the smooth part of the colour towards wood, keep the grain's own variation
    f = poly(FLOOR, 0.5)
    f[:1212, :1645] = 0  # steel base of the oven
    inside = (f > 0.5).astype(np.float32)
    norm = cv2.GaussianBlur(inside, (0, 0), 14) + 1e-3
    la, lb = (cv2.GaussianBlur(c * inside, (0, 0), 14) / norm for c in (a, b))
    m = f * (1 - smooth(lb, 8, 19))
    out["floor"] = (0.9 * m, WOOD_AB[0] - la, np.maximum(WOOD_AB[1] - lb, 0))
    return out


def stove_steel(L):
    """Steel of the stove, the oven glass and the black knobs."""
    knobs = ((cv2.GaussianBlur(L, (0, 0), 0.7) < 36) & (poly(KNOBS, 0.5) > 0.5)).astype(np.uint8)
    knobs = cv2.dilate(cv2.morphologyEx(knobs, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), np.ones((3, 3), np.uint8))
    return np.maximum(0.95 * poly(STOVE, 1), cv2.GaussianBlur(knobs.astype(np.float32), (0, 0), 0.8))


def burner_grates(L):
    """Black burner grates: only the dark metal, not the bright tiles and counter around it."""
    return poly(GRATES, 0.8) * (1 - smooth(cv2.GaussianBlur(L, (0, 0), 0.6), 66, 76))


def door_glare(L):
    """How much brighter than the clean door the lamp reflections are, column by column."""
    out = np.zeros((H, W), np.float32)
    col = cv2.GaussianBlur(L, (1, 0), sigmaX=0.01, sigmaY=4)  # vertical only: door grooves stay sharp
    for x0, x1, y0, y1 in DOOR_GLARE:
        top, bot = col[y0 - 6:y0 + 6, x0:x1].mean(0), col[y1 - 6:y1 + 6, x0:x1].mean(0)
        k = np.linspace(0, 1, y1 - y0, dtype=np.float32)[:, None]
        d = np.zeros((H, W), np.float32)
        d[y0:y1, x0:x1] = np.maximum(col[y0:y1, x0:x1] - (top * (1 - k) + bot * k), 0)
        out = np.maximum(out, cv2.GaussianBlur(d, (0, 0), 3))
    # Window reflection at the bottom of the last two doors: clean door only above it.
    ys = np.arange(H, dtype=np.float32)[:, None]
    for x0, x1, ref, start, wide in ((1262, 1335, 480, 575, 1335), (1343, 1366, 398, 556, 1390)):
        d = np.zeros((H, W), np.float32)
        d[start:700, x0:x1] = np.maximum(col[start:700, x0:x1] - col[ref - 6:ref + 6, x0:x1].mean(0), 0)
        d[:, x0:x1] = np.minimum(d[:, x0:x1], np.percentile(d[:, x0:x1], 75, axis=1, keepdims=True))  # door grooves
        if wide > x1:  # the narrow frame behind the handle gets the same amount as the door beside it
            d[start:700, x0:wide] = np.median(d[start:700, x0 + 4:x1 - 2], axis=1, keepdims=True)
        out = np.maximum(out, cv2.GaussianBlur(d, (0, 0), 2) * smooth(ys, start - 4, start + 10))
    return out * poly(UPPER, 1) * smooth(cv2.GaussianBlur(L, (0, 0), 1), 45, 65)


def lamp_glow(L):
    """Glow on the ceiling around the small lamps, and the white patch by the big light."""
    region = np.maximum.reduce([ellipse(((x, round(y - 0.35 * w)), (round(2.3 * w), round(1.75 * w))), 4)
                                for x, y, w in LAMPS] + [ellipse(((1702, 122), (56, 34)), 5)])
    ceiling = poly(CEILING, 0.5)
    lens = cv2.dilate((L > 95).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
    lens *= 1 - (ellipse(((1702, 122), (56, 30)), 0.5) > 0.5)
    clean = (ceiling > 0.99) & (region < 0.02) & (ellipse(((1697, 191), (105, 62)), 0.5) < 0.5)
    clean = cv2.erode(clean.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    back = cv2.GaussianBlur(L * clean, (0, 0), 28) / (cv2.GaussianBlur(clean, (0, 0), 28) + 1e-4)
    glow = np.maximum(cv2.GaussianBlur(L, (0, 0), 1.5) - back, 0)
    return glow * region * ceiling * (1 - cv2.GaussianBlur(lens, (0, 0), 1)) * (1 - ellipse(((1697, 191), (84, 40)), 2))


def window_view(lab):
    """Outside view: a little more contrast and colour. Returns (dL to subtract, da, db)."""
    m = np.maximum(poly(PANES[0], 1), poly(PANES[1], 1))
    L = lab[..., 0]
    new = 100 * np.clip(L / 100, 0, 1) ** 1.18                                  # brings the pale highlights down
    new += 0.22 * (L - cv2.GaussianBlur(L, (0, 0), 8)) * smooth(L, 15, 50)      # local contrast
    new = np.where(L > 80, np.minimum(new, L), new)                             # never brighten highlights
    return m * (L - np.clip(new, 0, 100)), 0.22 * m * lab[..., 1], 0.22 * m * lab[..., 2]


def tile_glare(L):
    """Lower the smooth glare on the tiles and strengthen the grout lines. Returns dL to subtract."""
    m = np.maximum(poly(TILES[0], 2), poly(TILES[1], 2)) * smooth(790 - np.arange(H, dtype=np.float32)[:, None], 0, 45)
    fine = cv2.GaussianBlur(L, (0, 0), 0.7)
    base = cv2.bilateralFilter(L, 0, 12, 8)
    base = cv2.GaussianBlur(base, (0, 0), 3)
    lower = 0.5 * np.maximum(base - 84, 0)
    line = np.clip(fine - cv2.GaussianBlur(L, (0, 0), 6), -4, 1)
    line *= (np.abs(fine - cv2.GaussianBlur(L, (0, 0), 6)) < 7) * smooth(base, 80, 85)
    return m * (lower - 0.9 * line)


def straighten(rgb):
    """Make the vertical lines vertical: fit their tilt over the frame and undo it with a smooth sideways warp."""
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    seg = cv2.createLineSegmentDetector().detect(gray)[0].reshape(-1, 4)
    seg[seg[:, 1] > seg[:, 3]] = seg[seg[:, 1] > seg[:, 3]][:, [2, 3, 0, 1]]
    x, y = seg[:, [0, 2]].mean(1), seg[:, [1, 3]].mean(1)
    length = seg[:, 3] - seg[:, 1]
    tilt = (seg[:, 2] - seg[:, 0]) / np.maximum(length, 1)
    outside = (((x > 1925) & (x < 2068)) | ((x > 2096) & (x < 2250))) & (y > 560) & (y < 830)
    objects = ((x < 380) & (y > 640) & (y < 1030)) | ((x > 540) & (x < 700) & (y < 555)) | ((x > 130) & (x < 400) & (y < 512))
    keep = (length > 90) & (np.abs(tilt) < 0.0175) & ~outside & ~objects
    x, y, length, tilt = x[keep], y[keep], length[keep], tilt[keep]
    u, v = x / W * 2 - 1, y / H * 2 - 1
    # Smooth field: a bump every ~0.17 across and ~0.5 down, held small where there are no lines.
    cu, cv = (c.ravel() for c in np.meshgrid(np.linspace(-1.1, 1.1, 14), np.linspace(-1.1, 1.1, 5)))
    basis = lambda a, b: np.exp(-((a[..., None] - cu) / 0.2) ** 2 - ((b[..., None] - cv) / 0.65) ** 2)
    A = basis(u, v)
    weight = length.copy()
    for _ in range(20):  # robust fit: lines that disagree with their neighbours count less
        Aw = A * weight[:, None]
        coef = np.linalg.solve(A.T @ Aw + 12 * np.eye(len(cu)), Aw.T @ tilt)
        weight = length / np.maximum(np.abs(tilt - A @ coef), 0.001) * 0.001
    gu, gv = np.meshgrid(np.linspace(-1, 1, 201), np.linspace(-1, 1, 135))
    field = basis(gu, gv) @ coef
    step = (field[1:] + field[:-1]) / 2 * (H / 134)
    shift = np.vstack([np.zeros((1, 201)), np.cumsum(step, 0)])
    shift -= shift[67:68]  # px at width W; the middle row stays in place
    pad = max(shift[:, -1].max(), -shift[:, 0].min(), 0) + 0.5  # smallest zoom that leaves no empty border
    zoom = 1 - 2 * pad / W
    print(f"straighten: {keep.sum()} lines, max shift {np.abs(shift).max():.1f} px, zoom {1 / zoom:.4f} (at {W} px)")
    shift = cv2.resize(shift.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC) * (w / W)
    mx = (np.arange(w, dtype=np.float32)[None] - w / 2) * np.float32(zoom) + w / 2 + shift
    my = np.repeat(((np.arange(h, dtype=np.float32) - h / 2) * np.float32(zoom) + h / 2)[:, None], w, 1)
    return cv2.remap(rgb, mx, my, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)


def recolour(src, da, db, sky, steel, dL):
    """Add da/db to LAB a/b. L keeps its original value, except where dL lowers the glare."""
    lab = cv2.cvtColor(src.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    L0 = lab[..., 0] - dL
    lab[..., 0] = L0
    lab[..., 1] += da
    lab[..., 2] += db
    # Skylight: done per pixel at full resolution, so its thin coloured rim goes too.
    for i in (0, 1):
        lab[..., i + 1] += sky * (CEILING_AB[i] - lab[..., i + 1])
    lab[..., 1:] *= 1 - steel[..., None]
    for _ in range(4):
        rgb = np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB), 0, 1)
        lab[..., 0] += L0 - cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab)[..., 0]
    return (np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB), 0, 1) * 255 + 0.5).astype(np.uint8)


def label(im, text):
    cv2.rectangle(im, (0, 0), (24 + 19 * len(text), 50), (0, 0, 0), -1)
    cv2.putText(im, text, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    return im


ZOOMS = [("Knobs + grates", (1300, 815, 1670, 965)), ("Window", (1890, 530, 2290, 790)),
         ("Tiles", (380, 560, 1080, 800)), ("Tiles 2", (1420, 690, 1900, 840)), ("Left edge", (0, 0, 560, 600))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--debug", type=Path)
    args = ap.parse_args()
    pil = Image.open(HERE / "kitchen.jpeg")
    src = np.asarray(pil.convert("RGB"))
    h, w = src.shape[:2]
    small = cv2.resize(src, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    small_lab = cv2.cvtColor(small, cv2.COLOR_RGB2Lab)
    parts = corrections(small_lab)
    dL = 0.85 * np.maximum(door_glare(small_lab[..., 0]), lamp_glow(small_lab[..., 0]))
    win_L, win_a, win_b = window_view(small_lab)
    dL = dL + tile_glare(small_lab[..., 0]) + win_L
    if args.debug:
        cv2.imwrite(str(args.debug / "dL.png"), np.clip(dL[:720] * 20, 0, 255).astype(np.uint8))
    steel = np.maximum(stove_steel(small_lab[..., 0]), burner_grates(small_lab[..., 0]))
    if args.debug:
        cv2.imwrite(str(args.debug / "steel.png"), (steel[810:1230, 1290:1680] * 255).astype(np.uint8))
    steel = cv2.resize(steel, (w, h), interpolation=cv2.INTER_LINEAR)
    dL = cv2.resize(dL, (w, h), interpolation=cv2.INTER_LINEAR)
    da = sum(m * x for m, x, _ in parts.values())
    db = sum(m * y for m, _, y in parts.values())
    da, db = da + win_a, db + win_b
    # A light blur keeps sensor noise out of the correction, so the texture stays as it was.
    da, db = (cv2.resize(cv2.GaussianBlur(d.astype(np.float32), (0, 0), 1.2), (w, h),
                         interpolation=cv2.INTER_LINEAR) for d in (da, db))
    sky = np.maximum(ellipse(SKYLIGHT, 5), ellipse(SKY_REFLECTION, 8))
    sky = cv2.resize(sky, (w, h), interpolation=cv2.INTER_LINEAR)
    res = src.copy()
    for y in range(0, h, 512):
        s = slice(y, y + 512)
        rgb = recolour(src[s], da[s], db[s], sky[s], steel[s], dL[s])
        touched = (np.abs(da[s]) + np.abs(db[s]) > 0.05) | (sky[s] > 0.01) | (np.abs(dL[s]) > 0.05) | (steel[s] > 0.01)
        res[s] = np.where(touched[..., None], rgb, src[s])

    res = straighten(res)
    exif = {"exif": pil.info["exif"]} if pil.info.get("exif") else {}
    Image.fromarray(res).save(HERE / "kitchen_fixed_v8.png", compress_level=3)  # lossless
    Image.fromarray(res).save(HERE / "kitchen_fixed_v8.jpg", quality=98, subsampling=0, **exif)

    versions = ((src, "Original"), (res, "Result"))
    size = (1800, round(1800 * h / w))
    pair = [label(cv2.resize(x, size, interpolation=cv2.INTER_AREA), t) for x, t in versions]
    Image.fromarray(np.hstack(pair)).save(HERE / "kitchen_compare_v8.jpg", quality=93)

    rows = []
    for name, (x0, y0, x1, y1) in ZOOMS:
        k = w / W
        row = []
        for x, t in versions:
            c = x[round(y0 * k):round(y1 * k), round(x0 * k):round(x1 * k)]
            row.append(label(cv2.resize(c, (1100, round(1100 * c.shape[0] / c.shape[1])), interpolation=cv2.INTER_AREA),
                             f"{name}: {t}"))
        rows.append(np.hstack(row))
    Image.fromarray(np.vstack(rows)).save(HERE / "kitchen_zoom_v8.jpg", quality=93)

    # Report
    s0 = cv2.cvtColor(small, cv2.COLOR_RGB2Lab)
    s1 = cv2.cvtColor(cv2.resize(res, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    print(f"L change: mean {np.abs(s1 - s0)[..., 0].mean():.3f}, 99.9% {np.percentile(np.abs(s1 - s0)[..., 0], 99.9):.2f}")
    print(f"pixels changed at all: {(res != src).any(-1).mean() * 100:.1f}%")
    for name, (m, _, _) in parts.items():
        sel = m > 0.5
        print(f"{name:10s} a/b {np.round(s0[sel].mean(0)[1:], 1)} -> {np.round(s1[sel].mean(0)[1:], 1)}")
    if args.debug:
        vis = (small * 255 * 0.45).astype(np.uint8)
        cols = [(255, 60, 60), (60, 255, 60), (60, 60, 255), (255, 255, 0), (0, 255, 255), (255, 0, 255)] * 3
        for (m, _, _), c in zip(parts.values(), cols):
            vis = (vis + m[..., None] * np.array(c) * 0.5).clip(0, 255).astype(np.uint8)
        Image.fromarray(vis).save(args.debug / "mask.jpg")


if __name__ == "__main__":
    main()
