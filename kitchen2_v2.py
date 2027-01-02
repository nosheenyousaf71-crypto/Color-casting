"""kitchen 2.jpg, version 2. Starts from the original photo and uses the approved mask of kitchen2_final.py unchanged.

Whites: soft warm white, lifted in L. Walls and tiles: calmer beige, small lift. Worktop and dishwasher: neutral grey. Wood: own colour.
Writes kitchen2_final_v2.jpg and kitchen2_before_after_v2.jpg; version 1 is not touched.
"""
import cv2
import numpy as np

from kitchen2_final import HERE, K, OWN, area, build

WORKTOP = [(690, 1170), (893, 1063), (1070, 1045), (1225, 1025), (1362, 1013), (1414, 1008), (1480, 1004), (1640, 1021), (1713, 1024), (2183, 1065), (2308, 1084), (2308, 1154), (2077, 1124), (1782, 1097), (1636, 1071), (1587, 1073), (1418, 1098), (1255, 1120),
           (1450, 1152), (1597, 1175), (1782, 1210), (1992, 1243), (1993, 1267), (1970, 1283), (1466, 1444), (1440, 1444), (1219, 1375), (910, 1250)]
DISHWASHER = [(1782, 1097), (2079, 1123), (2077, 1546), (2059, 1545), (1971, 1520), (1970, 1283), (1993, 1267), (1992, 1243), (1782, 1210)]
FLOOR = [(0, 1203), (66, 1198), (193, 1185), (236, 1179), (250, 1165), (600, 1165), (640, 1568), (0, 1568)]
FLOOR_RIGHT = [(1971, 1522), (2075, 1541), (2196, 1568), (1971, 1568)]
TABLE = [(262, 1000), (300, 996), (448, 996), (633, 1043), (655, 1052), (545, 1080), (540, 1150), (430, 1160), (415, 1400), (392, 1400), (385, 1140), (320, 1085)]
FRONT_CHAIRS = [(548, 1062), (680, 1030), (783, 1006), (801, 1080), (806, 1105), (700, 1165), (910, 1240), (1219, 1375), (1216, 1568), (620, 1568)]
CHAIR_ZONE = [(130, 930), (1230, 930), (1230, 1060), (900, 1400), (130, 1400)]
PAINTING = [(672, 738), (751, 731), (754, 871), (675, 874)]


def soft(*polys):
    return cv2.GaussianBlur(np.max([area(p) for p in polys], axis=0), (0, 0), 1.0)


def lift(L, g):
    """Brighter middle tones; black and white stay, order of tones stays."""
    return L + g * L * (1 - L / 100)


def classes(L, b):
    fine = cv2.GaussianBlur(L, (0, 0), 1.0)
    dark = np.clip((24 - fine) / 5, 0, 1)
    white = build_mask
    chairs = np.maximum(soft(FRONT_CHAIRS), soft(CHAIR_ZONE) * dark)
    y = np.arange(L.shape[0], dtype=np.float32)[:, None] / K
    beige = np.clip((cv2.GaussianBlur(b, (0, 0), 1.0) - 17) / 5, 0, 1) * np.clip((fine - 21) / 4, 0, 1) * (y < 1110)      # wall seen beside the chairs
    chairs *= (1 - beige) * (1 - soft([(646, 900), (661, 900), (661, 978), (646, 978)]))                                 # shadow line of the back door
    grey = np.maximum(soft(WORKTOP) * (1 - np.maximum(soft(FRONT_CHAIRS), soft(CHAIR_ZONE)) * dark), soft(DISHWASHER))
    wood = np.maximum.reduce([soft(FLOOR, FLOOR_RIGHT), soft(TABLE), soft(PAINTING), chairs * (1 - grey)])
    glass = soft(*OWN[:6])
    grey = grey * (1 - white)
    wood = wood * (1 - white) * (1 - grey)
    glass = glass * (1 - white) * (1 - grey) * (1 - wood)
    return white, grey, wood, glass, 1 - white - grey - wood - glass


def main():
    global build_mask
    img = cv2.imread(str(HERE / "kitchen 2.jpg"))
    lab = cv2.cvtColor(img.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    build_mask = build(lab)
    L, ab = lab[..., 0], lab[..., 1:]
    white, grey, wood, glass, wall = classes(L, ab[..., 1])
    own_dark = np.clip((cv2.GaussianBlur(L, (0, 0), 1.5) - 7) / 9, 0, 1)        # black pans, TV and handles are not lifted
    warm = lambda a, b: np.dstack([a * L, b * L])
    newL_white = lift(L, 0.90)
    white_ab = np.dstack([0.012 * newL_white, 0.045 * newL_white]) * np.clip((100 - newL_white) / 12, 0, 1)[..., None] + 0.05 * np.maximum(ab, 0)
    strong = np.clip((np.hypot(ab[..., 0], ab[..., 1]) - 7) / 5, 0, 1)[..., None]      # pans hanging in front of the window
    parts = [(white, newL_white, white_ab),
             (grey, lift(L, 0.30), 0.08 * ab + warm(0.002, 0.01)),
             (wood, lift(L, 0.12), 0.90 * ab),
             (glass, L, ab * (1 - 0.5 * strong)),
             (wall, lift(L, 0.40 * own_dark), ab * np.array([0.36, 0.46], np.float32))]
    new = np.zeros_like(lab)
    for w, l, c in parts:
        new[..., 0] += w * l; new[..., 1:] += w[..., None] * c
    out = np.clip(np.round(cv2.cvtColor(new, cv2.COLOR_LAB2BGR) * 255), 0, 255).astype(np.uint8)
    final = HERE / "kitchen2_final_v2.jpg"
    cv2.imwrite(str(final), out, [cv2.IMWRITE_JPEG_QUALITY, 98, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
    saved = cv2.imread(str(final))
    pair = []
    for p, t in ((img, "BEFORE"), (saved, "AFTER v2")):
        s = cv2.resize(p, (1400, 933), interpolation=cv2.INTER_AREA); head = np.full((60, 1400, 3), 255, np.uint8)
        cv2.putText(head, t, (20, 43), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (30, 30, 30), 2, cv2.LINE_AA); pair.append(np.vstack([head, s]))
    cv2.imwrite(str(HERE / "kitchen2_before_after_v2.jpg"), np.hstack([pair[0], np.full((993, 12, 3), 255, np.uint8), pair[1]]), [cv2.IMWRITE_JPEG_QUALITY, 94])

    # averages of the saved file, whole areas
    after = cv2.cvtColor(saved.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    hsv = [cv2.cvtColor(i.astype(np.float32) / 255, cv2.COLOR_BGR2HSV)[..., 1] for i in (img, saved)]
    y, x = np.mgrid[0:L.shape[0], 0:L.shape[1]] / K
    w1 = white > 0.99; ceil = w1 & ((y < 500 - 0.0 * x) & (x < 1413) & (y < 560) | (x > 1413) & (y < 408) & (x > 1207) & (y < 420))
    cab = np.max([area(p) for p in CABINETS], axis=0) > 0.99
    wallpure = (wall > 0.99) & (L > 22) & (area(WALLS) > 0.99)
    sets = {"ceiling": ceil, "cabinets": w1 & cab, "doors, trim, railing": w1 & ~ceil & ~cab, "walls and beam": wallpure,
            "worktop": (grey > 0.99) & (area(WORKTOP) > 0.99), "dishwasher": (grey > 0.99) & (area(DISHWASHER) > 0.99),
            "floor": (wood > 0.99) & (area(FLOOR) > 0.99) & (L > 24), "wood table": (wood > 0.99) & (area(TABLE) > 0.99) & (L > 15)}
    print(f"{'area':22s}{'L':>6s}{'a':>6s}{'b':>6s}   ->{'L':>6s}{'a':>6s}{'b':>6s}   chroma before/after   HSV sat before/after")
    for n, s in sets.items():
        p, q = lab[s].mean(0), after[s].mean(0)
        c = [np.hypot(i[s][:, 1], i[s][:, 2]).mean() for i in (lab, after)]
        print(f"{n:22s}{p[0]:6.1f}{p[1]:6.1f}{p[2]:6.1f}   ->{q[0]:6.1f}{q[1]:6.1f}{q[2]:6.1f}   {c[0]:6.1f} {c[1]:6.1f}         {hsv[0][s].mean():.3f} {hsv[1][s].mean():.3f}")
        if n in ("walls and beam", "floor", "wood table"):
            assert c[1] <= c[0] and hsv[1][s].mean() <= hsv[0][s].mean(), n + " is more saturated than the original"
    print("white pixels with b < -1 (blue): %.3f%%" % (100 * (after[w1][:, 2] < -1).mean()))


CABINETS = [[(1556, 405), (2022, 405), (2022, 836), (1556, 836)], [(1216, 1060), (1784, 1060), (1784, 1215), (1216, 1215)], [(1216, 1280), (1972, 1280), (1972, 1568), (1216, 1568)], [(2070, 1120), (2310, 1120), (2310, 1568), (2070, 1568)]]
WALLS = [(0, 0), (1200, 0), (1700, 410), (1560, 460), (1560, 570), (1420, 590), (1420, 1000), (1000, 1000), (1000, 610), (760, 630), (760, 980), (655, 900), (655, 560), (430, 560), (430, 850), (60, 540), (0, 160)]

if __name__ == "__main__":
    main()
