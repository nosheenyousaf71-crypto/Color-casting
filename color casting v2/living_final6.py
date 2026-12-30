"""Living room, step 6 (on top of living_fixed_v5.png): last small casts, and the bench back to its own colour.

    python living_final6.py    # writes living_fixed_v6.png/.jpg, living_compare_v6.jpg, living_zoom_v6.jpg

Coordinates are those of an 1800 px wide copy; every mask is drawn at full size.
"""
import cv2
import numpy as np
from PIL import Image

from living_fix import H, HERE, W, label, recolour, smooth
from living_glow import K, fill

BENCH = [(1203.9, 689.2), (1247.2, 678.4), (1591, 698.5), (1601.4, 717.6), (1601.4, 876), (1570.5, 876), (1570.5, 732.9),
         (1410, 719.8), (1259.9, 707.2), (1259.9, 787), (1243.7, 786), (1243.7, 705.9), (1222.7, 704), (1222.7, 808), (1204, 808)]
WALL = [(1166, 640), (1700, 655), (1700, 790), (1570, 776), (1410, 757.3), (1260, 741.3), (1193, 733.3), (1166, 724)]
KITCHEN = [(689.3, 475.5), (751.2, 462.5), (751.2, 723.6), (690, 711.8)]
SKIRTING = [
    [(751, 729.3), (801.5, 738.3), (801.5, 762), (751, 751.6)],
    [(800.8, 765.3), (945.6, 796.3), (945.6, 830.8), (800.8, 794.8)],
    [(946, 796.3), (1077.3, 753.8), (1077.3, 781.3), (946, 830.8)],
    [(1135, 734), (1166, 724.4), (1166, 745), (1135, 757)],
    [(1166, 724.4), (1193, 727), (1193, 733.6), (1260, 741.8), (1410, 757.8), (1570, 776.8), (1700, 791), (1700, 810.5),
     (1570, 795.6), (1410, 775.6), (1190, 747.7), (1166, 745)],
]
MARBLE = [(1078.5, 384), (1131.5, 371.5), (1131.5, 450), (1078.5, 450)]
CABINETS = [(0, 377.5), (605.5, 467.5), (605.5, 718.5), (0, 791)]
FRAME = [(605.5, 464), (613.6, 462), (613.6, 721.8), (605.5, 720.6)]


def main():
    load = lambda n: np.asarray(Image.open(HERE / n).convert("RGB"))
    pil = Image.open(HERE / "living room.jpg")
    prev, v4 = load("living_fixed_v5.png"), load("living_fixed_v4.png")
    res = prev.copy()
    h, w = prev.shape[:2]
    touched = np.zeros((h, w), bool)

    def area(pts, change, feather=0.25, without=None):
        """change(lab, blur, y) -> target a, b and strength, inside one polygon. L stays."""
        p = np.array(pts)
        x0, y0 = np.maximum(np.floor((p.min(0) - 3) * K).astype(int), 0)
        x1, y1 = np.minimum(np.ceil((p.max(0) + 3) * K).astype(int), (w, h))
        org, size = (x0 / K, y0 / K), (y1 - y0, x1 - x0)
        m = fill(pts, feather * K, K, size, org)
        if without is not None:
            m = m * (1 - fill(without, 0.2 * K, K, size, org))
        m[m < 0.01] = 0
        crop = res[y0:y1, x0:x1]
        lab = cv2.cvtColor(crop.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
        core = (m > 0.6).astype(np.float32)

        def blur(c, s):
            f = 4                                      # small copy: fast, and smooth is all it needs
            sz = (max(size[1] // f, 1), max(size[0] // f, 1))
            n, d = (cv2.resize(q, sz, interpolation=cv2.INTER_AREA) for q in (c * core, core))
            q = cv2.GaussianBlur(n, (0, 0), s * K / f) / np.maximum(cv2.GaussianBlur(d, (0, 0), s * K / f), 1e-3)
            return cv2.resize(q, size[::-1], interpolation=cv2.INTER_LINEAR)

        da, db = change(lab, blur, (np.arange(size[0], dtype=np.float32) / K + org[1])[:, None])
        new = recolour(crop, (m * da).astype(np.float32), (m * db).astype(np.float32))
        res[y0:y1, x0:x1] = np.where(m[..., None] > 0, new, crop)
        touched[y0:y1, x0:x1] |= m > 0

    neutral = lambda lab, blur, y: (-0.93 * lab[..., 1], -0.93 * lab[..., 2])

    def kitchen(lab, blur, y):
        L, a, b = cv2.split(lab)
        steel = smooth(blur(L, 0.6), 52, 66) * (1 - smooth(np.hypot(blur(a, 0.6), blur(b, 0.6)), 9, 15))
        la, lb = blur(a, 2), blur(b, 2)
        stone_a, stone_b = 0.75 * np.maximum(1.0 - la, 0), -0.25 * np.maximum(lb - 6, 0)
        return steel * -0.85 * a + (1 - steel) * stone_a, steel * -0.8 * b + (1 - steel) * stone_b

    def marble(lab, blur, y):
        f = 1 - smooth(y, 425, 448)
        return 0.85 * f * np.maximum(1.2 - blur(lab[..., 1], 4), 0), 0.6 * f * np.maximum(9 - blur(lab[..., 2], 4), 0)

    def skirting(lab, blur, y):
        return 0.85 * (0.0 - blur(lab[..., 1], 3)), 0.85 * (2.0 - blur(lab[..., 2], 3))

    def cabinets(lab, blur, y):
        return 0.8 * (0.6 - blur(lab[..., 1], 6)), 0.8 * (-0.2 - blur(lab[..., 2], 6))

    area(KITCHEN, kitchen)
    area(WALL, neutral, without=BENCH)
    for s in SKIRTING:
        area(s, skirting, without=BENCH)
    area(MARBLE, marble)
    area(CABINETS, cabinets)
    area(FRAME, neutral)

    # Bench: its own pixels from before step 5
    x0, y0, x1, y1 = (round(v * K) for v in (1195, 670, 1610, 885))
    m = fill(BENCH, 0.2 * K, K, (y1 - y0, x1 - x0), (x0 / K, y0 / K))[..., None]
    c = res[y0:y1, x0:x1]
    res[y0:y1, x0:x1] = np.where(m > 0.01, c * (1 - m) + v4[y0:y1, x0:x1] * m + 0.5, c).astype(np.uint8)
    touched[y0:y1, x0:x1] |= m[..., 0] > 0.01

    # Threshold: soften the line between sunlit tiles and wood over about two pixels of the small copy
    x0, y0, x1, y1 = (round(v * K) for v in (622, 710, 748, 735))
    line = np.zeros((y1 - y0, x1 - x0), np.float32)
    pts = (np.array([(630, 720.4), (660, 719.6), (712, 719.6), (730, 720.4), (742, 722.8)]) * K - (x0, y0)).round().astype(np.int32)
    cv2.polylines(line, [pts], False, 1.0, round(2.6 * K))
    line = cv2.GaussianBlur(line, (0, 0), 0.8 * K)[..., None]
    line[line < 0.01] = 0
    c = res[y0:y1, x0:x1].astype(np.float32)
    soft = cv2.GaussianBlur(c, (0, 0), sigmaX=0.4 * K, sigmaY=1.3 * K)
    res[y0:y1, x0:x1] = np.where(line > 0, c * (1 - line) + soft * line + 0.5, c).astype(np.uint8)
    touched[y0:y1, x0:x1] |= line[..., 0] > 0

    exif = {"exif": pil.info["exif"]} if pil.info.get("exif") else {}
    Image.fromarray(res).save(HERE / "living_fixed_v6.png", compress_level=1)
    Image.fromarray(res).save(HERE / "living_fixed_v6.jpg", quality=98, subsampling=0, **exif)
    versions = ((prev, "Previous"), (res, "New"))
    pair = [label(cv2.resize(x, (W, H), interpolation=cv2.INTER_AREA), t) for x, t in versions]
    Image.fromarray(np.hstack(pair)).save(HERE / "living_compare_v6.jpg", quality=93)
    rows = []
    for name, (a, b, c, d) in (("Kitchen", (590, 450, 810, 780)), ("Bench + radiator", (1160, 640, 1720, 890)),
                               ("Skirting", (740, 700, 1200, 850)), ("Marble", (1060, 340, 1200, 520)),
                               ("Cabinet end", (440, 430, 700, 740))):
        rows.append(np.hstack([label(cv2.resize(x[round(b * K):round(d * K), round(a * K):round(c * K)],
                    (1000, round(1000 * (d - b) / (c - a))), interpolation=cv2.INTER_AREA), f"{name}: {t}") for x, t in versions]))
    Image.fromarray(np.vstack(rows)).save(HERE / "living_zoom_v6.jpg", quality=92)

    changed = (res != prev).any(-1)
    core = fill([(1212, 690), (1248, 681), (1588, 700.5), (1598, 716)], 0, K, (h, w)) > 0
    print("size", res.shape[1::-1], f"changed {changed.mean() * 100:.1f}%, outside the areas {int((changed & ~touched).sum())}")
    print("bench top: max difference from v4", int(np.abs(res[core].astype(int) - v4[core]).max()))
    small = [cv2.GaussianBlur(cv2.cvtColor(cv2.resize(x, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255,
                                           cv2.COLOR_RGB2Lab), (0, 0), 1.5) for x in (prev, res)]
    for name, (x, y) in {"stove steel": (712, 691), "radiator by bench": (1300, 716), "skirting passage": (870, 795), "skirting shelf": (1010, 800),
                         "skirting fridge": (1150, 740), "marble top": (1105, 393), "cabinet end": (580, 600), "frame": (609, 600)}.items():
        print(f"{name}: {small[0][y, x].round(1)} -> {small[1][y, x].round(1)}")


if __name__ == "__main__":
    main()
