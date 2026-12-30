"""Step 5: remove the cast on white surfaces, floor, lamp, stones, sofa, curtains, bear print and railing. LAB a/b only; lightness changes only where light patches are evened out (wall by the curtain, floor, bench top).
Needs seg.npz and disp.npy (room02_seg_depth.py) and masks.npz (room02_edges.py) in the work folder.

    python room02_final.py <work folder>    # writes 02_overlay.jpg and 02_final.jpg
"""
import sys
from pathlib import Path
import cv2
import numpy as np
from room02_fix import KEEP, WHITE, step

HERE = Path(__file__).parent
NEAR, FAR = 1.0, 0.98          # share of the cast removed next to the window / far from it

# hand-measured zones, 2353 x 1568 coordinates: fill what the models left open
FLOOR = [[(160, 1192), (487, 1124), (545, 1138), (690, 1100), (870, 1054), (1020, 1038), (1150, 1058), (1350, 1103), (1465, 1131), (1610, 1166),
          (1620, 1168), (1750, 1200), (1950, 1240), (1950, 1472), (1752, 1564), (1744, 1568),
          (207, 1568), (206, 1543), (196, 1506), (183, 1481), (165, 1455), (155, 1425), (149, 1402)]]
ON_FLOOR = [
    [(236, 1484), (262, 1448), (445, 1364), (445.5, 1100), (472.5, 1100), (473, 1368), (575, 1334), (592, 1348), (556, 1375), (573, 1400),
     (560, 1432), (505, 1468), (534, 1512), (512, 1527), (482, 1494), (420, 1505), (360, 1500), (330, 1478), (330, 1462), (255, 1484)],
    [(542, 1100), (600, 1085), (692, 1088), (690, 1190), (650, 1230), (570, 1240), (546, 1225)],
    [(1748, 1200), (1828, 1200), (1843, 1232), (1842, 1248), (1825, 1260), (1800, 1265), (1765, 1259), (1741, 1242), (1739, 1230), (1752, 1222)],
    [(1306, 1568), (1306, 1543), (1325, 1529), (1345, 1531), (1403, 1568)], [(1936, 1346), (1952, 1343), (1952, 1381), (1936, 1372)],
]
LEGS = [([(831, 990), (831, 1080), (845, 1096), (880, 1104), (891, 1090), (891, 1000)], 9), ([(1018, 980), (1018, 1089)], 8),
        ([(1135, 985), (1136, 1080), (1147, 1099), (1195, 1083), (1206, 1062)], 10),
        ([(1357, 1025), (1357, 1140), (1366, 1156), (1405, 1137), (1416, 1112)], 11),
        ([(1469, 1080), (1469, 1188), (1474, 1202), (1488, 1210), (1590, 1209), (1603, 1201), (1608, 1188), (1608, 1100)], 12)]
GREY = [  # grey, black or black-and-white things: left curtain, right curtain, bear print
    [(1226, 603), (1316, 596), (1318, 988), (1226, 976)],
    [(2085, 490), (2330, 478), (2330, 605), (2275, 660), (2275, 1310), (2158, 1262), (2158, 880), (2085, 880)],
    [(0, 855), (478, 840), (487, 1118), (163, 1187), (160, 1090), (130, 1040), (60, 993), (0, 985)],
]
RAIL = [[(1003, 828), (1950, 872), (1950, 890), (1003, 842)], [(1241, 846), (1250, 846), (1250, 980), (1241, 980)],
        [(1423, 855), (1434, 855), (1434, 1010), (1423, 1010)], [(1663, 866), (1675, 866), (1675, 945), (1663, 945)]]
STONES = [[(345, 1455), (358, 1428), (400, 1406), (460, 1401), (478, 1428), (488, 1466), (440, 1484), (400, 1489), (352, 1476)],
          [(385, 1402), (440, 1368), (440, 1392)], [(470, 1390), (515, 1364), (548, 1372), (562, 1400), (545, 1432), (504, 1460), (480, 1420)]]
SHADE = [[(222, 490), (300, 486), (440, 495), (512, 520), (512, 650), (400, 652), (222, 632)]]
FABRIC = [[(228, 505), (250, 497), (290, 493), (368, 498), (430, 507), (480, 519), (509, 536), (509, 641), (470, 631), (400, 622), (340, 618), (280, 617),
           (240, 621), (226, 626)]]                                       # black outside of the shade
ARM = [[(362, 458), (624, 458), (624, 618), (511, 600), (511, 533), (480, 517), (430, 505), (362, 496)]]
PLATE = [[(332, 1470), (334, 1457), (345, 1451), (360, 1422), (385, 1403), (410, 1388), (440, 1369), (474, 1366), (525, 1364), (555, 1374), (562, 1384),
          (571, 1400), (566, 1420), (540, 1441), (503, 1467), (480, 1480), (440, 1493), (400, 1500), (365, 1497), (342, 1485)]]   # stones on their black plate
NEAR_LAMP = [[(158, 1187), (300, 1156), (447, 1125), (475, 1118), (487, 1117), (520, 1135), (545, 1136), (690, 1099), (870, 1052), (870, 1568), (207, 1568),
              (206, 1543), (196, 1506), (183, 1481), (165, 1455), (155, 1425), (149, 1402)]]                                    # floor by lamp, print, basket
# light evening (lightness changes only here)
GLOW = [[(873, 517), (1000, 544), (1125, 574), (1227, 600), (1227, 975), (873, 975)]]                 # wall beside the curtain
POTS = [[(925, 928), (979, 928), (977, 973), (928, 973)], [(982, 923), (1028, 923), (1027, 946), (1017, 960), (1019, 976), (993, 976), (995, 960), (983, 946)],
        [(1029, 918), (1086, 918), (1084, 950), (1076, 973), (1040, 973), (1031, 955)]]
TOP = [[(1150, 986), (1197, 978), (1243, 984.5), (1310, 994.5), (1343, 999), (1403, 1007.5), (1427, 1010.5), (1470, 1017.5), (1552, 1042), (1588, 1058),
        (1573, 1060.5), (1543, 1062.5), (1487, 1061.5), (1470, 1071), (1440, 1058), (1410, 1044), (1363, 1037), (1300, 1028), (1250, 1020), (1197, 1008), (1150, 1000)],
       [(1022, 978), (1024, 969), (1128, 970), (1130, 976), (1145, 980), (1140, 985), (1080, 979)]]    # bench top
SCREEN = [[(911.5, 780), (1003.5, 781), (1003.5, 850), (911.5, 850)], [(1003, 833), (1250, 843), (1250, 850.5), (1003, 839)],
          [(1101.5, 838), (1106.5, 838), (1106.5, 975), (1101.5, 975)]]                              # paper screen, rail, post in front of the wall
POT7 = [[(1471, 976), (1485, 974), (1535, 976), (1551.5, 983), (1549, 1044), (1540, 1052), (1508, 1055), (1482, 1050), (1474, 1040)]]
POT_SHADE = [[(1412, 1010), (1470, 1017.5), (1552, 1042), (1586, 1058), (1543, 1061.5), (1487, 1060.5), (1440, 1040), (1405, 1024)]]   # bench round pot 7
ON_TOP = [[(1471, 975), (1553, 975), (1551, 1045), (1541, 1053), (1510, 1055.5), (1482, 1051), (1473, 1041)]]
RED = [[(830, 812), (985, 812), (985, 935), (830, 935)]]                              # red leaves on the bench
CURTAIN = [[(1228, 603), (1316, 596), (1318, 994), (1310, 993), (1243, 983), (1228, 981)], [(2122, 488), (2330, 478), (2330, 605), (2275, 660), (2275, 1310), (2158, 1262), (2158, 880), (2122, 880)]]
JOINTS = [([(1357, 1040), (1360, 1028), (1367, 1023), (1388, 1018), (1410, 1009)], 4), ([(1137, 1010), (1140, 994), (1148, 986), (1168, 985), (1185, 982), (1197, 977)], 4)]
CREAM = [[(0, 975), (18, 975), (20, 992), (55, 990), (120, 1030), (160, 1095), (150, 1402), (100, 1300), (66, 1240), (0, 1262)]]
TOWEL = [[(0, 1318), (80, 1310), (110, 1360), (134, 1418), (118, 1500), (50, 1540), (0, 1553)]]
BASE = [[(0, 1262), (66, 1246), (100, 1300), (149, 1402), (155, 1425), (165, 1455), (183, 1481), (196, 1506), (206, 1543), (207, 1568), (0, 1568)]]


def window_weight(disp, window):
    """1 at the window, 0 at the point of the room farthest from it (pseudo 3D from the relative depth)."""
    s = 8
    d = cv2.resize(disp, None, fx=1 / s, fy=1 / s, interpolation=cv2.INTER_AREA)
    win = cv2.resize(window.astype(np.uint8), d.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
    d = (d - d.min()) / np.ptp(d)
    zz = 1 / (d + 0.15)
    h, w = d.shape
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    p = np.dstack([(x - w / 2) / w * zz, (y - h / 2) / w * zz, zz])
    q = p[win][:: max(int(win.sum()) // 300, 1)]
    dist = np.min([np.linalg.norm(p - c, axis=2) for c in q], axis=0)
    dist = np.clip(dist / np.percentile(dist, 98), 0, 1).astype(np.float32)
    return 1 - cv2.GaussianBlur(dist, (0, 0), 6)


def main():
    work = Path(sys.argv[1])
    img = cv2.imread(str(HERE / "02_true.jpg"))
    h, w = img.shape[:2]
    k = w / 2353
    pts = lambda p: np.round(np.array(p) * k).astype(np.int32)

    def fill(polys, soft=0.6, lines=()):
        m = np.zeros((h, w), np.uint8)
        for p in polys:
            cv2.fillPoly(m, [pts(p)], 255)
        for p, t in lines:
            cv2.polylines(m, [pts(p)], False, 255, round(t * k))
        return cv2.GaussianBlur(m, (0, 0), soft * k).astype(np.float32) / 255

    full = lambda q: cv2.resize(q, (w, h), interpolation=cv2.INTER_LINEAR)
    masks, disp = np.load(work / "masks.npz"), np.load(work / "disp.npy")
    lab = cv2.cvtColor(img.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    L, a, b = (cv2.GaussianBlur(lab[..., i], (0, 0), 1.2) for i in range(3))
    c = np.hypot(a, b)
    leaf = step(-a, 5, 9)

    # what may be changed: matted model masks plus the measured zones, then a colour check per pixel
    warm = step(b, -2, 2)
    pale = ((1 - step(c, 14, 22)) * (1 - warm) + (1 - step(c, 9, 17)) * warm) * step(L, 42, 60) * (1 - leaf * np.maximum(step(b, -1, 4), 1 - step(L, 68, 80)))   # bright cyan is light, not a leaf
    kept = fill(KEEP) * step(b, -2.5, 0)
    white = np.maximum(full(masks["white_alpha"]).astype(np.float32) / 255, fill(WHITE)) * (1 - kept) * pale
    zone = fill(FLOOR)
    floor = np.maximum(full(masks["floor_alpha"]).astype(np.float32) / 255 * zone, zone) * (1 - fill(ON_FLOOR, 0.5, LEGS)) * (1 - leaf * step(b, -1, 4))   # cyan light is not a leaf

    weight = window_weight(disp, masks["window"])
    s = full(FAR + (NEAR - FAR) * weight)
    f = 1 - s * white * (1 - floor)
    A, B = lab[..., 1] * f, lab[..., 2] * f

    # floor: only the blue daylight sheen moves back to the board colour; orange bounce far above it is halved
    def wide(q):
        r = cv2.resize(q, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        return cv2.resize(cv2.GaussianBlur(r, (0, 0), k), (w, h), interpolation=cv2.INTER_LINEAR)

    n = np.maximum(wide(floor), 1e-3)
    l0, a0, b0 = (wide(lab[..., i] * floor) / n for i in range(3))
    tb = np.interp(l0, [0, 40, 60, 75, 88, 100], [20, 29, 26, 20.5, 14, 6]).astype(np.float32)
    ta = np.interp(l0, [0, 40, 60, 75, 88, 100], [10, 14, 11.5, 7.5, 4.5, 1.5]).astype(np.float32)
    blue = step(tb - b0, 2, 9) * floor * step(L, 12, 35) * s
    A += blue * np.maximum(ta - a0, 0)
    B += blue * np.maximum(tb - b0, 0)
    body = floor * step(L, 12, 35)
    A -= 0.75 * body * np.maximum(a0 - ta - 1, 0)
    B -= 0.75 * body * np.maximum(b0 - tb - 2, 0)

    # everything else that carries a cast
    def scale(q):
        A[:] *= q
        B[:] *= q

    leaves = np.maximum(leaf, step(cv2.GaussianBlur(leaf, (0, 0), 2 * k), 0.5, 0.8))
    shade = fill(SHADE)                                        # the warm glow in the weave stays, purple and blue go
    A[:] = (1 - shade) * A + shade * np.minimum(A, 0.7 * np.maximum(B, 0))
    objects = fill(ON_FLOOR, 0.5, LEGS)
    a_gate = np.maximum(1 - step(a, 9, 15), np.maximum(shade, fill(ON_FLOOR[:1], 0.5)))   # lamp stand: purple too
    scale(1 - 0.98 * step(-b, 0, 2) * a_gate * (1 - leaves) * (1 - zone * (1 - objects)) * (1 - white))        # blue light
    scale(1 - 0.98 * fill(GREY) * (1 - leaves) * (1 - step(b, 7, 13)) * (1 - step(a, 18, 26)) * step(b, -3, 0))  # purple / warm on grey
    scale(1 - 0.8 * fill(RAIL) * (1 - leaves) * (1 - step(c, 14, 22)) * step(b, 0, 2))
    glass = fill([[(1316, 596), (1950, 508), (1950, 1238), (1620, 1165), (1316, 1090)]]) * (1 - floor)
    scale(1 - 0.95 * glass * step(-a, 1, 4) * (1 - step(b, 1, 5)) * step(L, 55, 70))                           # cyan on the glass behind the plant
    towel = fill(TOWEL)
    for area, cap, q in ((fill(STONES), 3, 0.9), (fill(CREAM), 7, 0.8), (towel, 5, 0.75), (fill(BASE) * (1 - towel), 11, 0.75)):
        scale(1 - q * area * np.clip(1 - cap / np.maximum(c, 1e-3), 0, 1) * step(L, 12, 30))                   # orange bounce

    # lamp: black fabric, arm and plate are colourless, only the lit inside of the shade stays warm
    dark = shade * (1 - step(L, 45, 62))
    scale(1 - 0.98 * np.maximum.reduce([fill(FABRIC, 0.4), fill(ARM), fill(PLATE), dark]))
    # floor by the lamp, below the bear print and round the basket: no more colour than clean wood of that brightness
    cn = np.hypot(cv2.GaussianBlur(A, (0, 0), 1.2), cv2.GaussianBlur(B, (0, 0), 1.2))
    cap = np.interp(L, [0, 12, 25, 40, 50, 60, 100], [0, 2, 9, 21, 27, 31, 31]).astype(np.float32)
    basket = fill(ON_FLOOR[1:2], 0.5)
    scale(1 - fill(NEAR_LAMP, 0.4) * (1 - basket) * (1 - leaves) * np.clip(1 - cap / np.maximum(cn, 1e-3), 0, 1))

    # blue daylight on veins, stems and glossy leaves: back to the green of the leaf itself, clean green is not touched
    a1, b1 = cv2.GaussianBlur(A, (0, 0), 1.0), cv2.GaussianBlur(B, (0, 0), 1.0)
    free = 1 - basket                                            # its teal stripes are real
    fir = fill([[(940, 806), (1062, 806), (1062, 928), (940, 928)]], 2)   # naturally blue-green
    need = np.maximum((0.62 - 0.3 * fir) * np.maximum(-a1, 0) - b1, 0)
    green = step(-a1, 4, 9)
    B += free * green * need
    tint = free * (1 - green) * np.maximum(step(-b1, 0, 2), step(-a1, 1, 4) * (1 - step(b1, 2, 6)) * step(L, 55, 70)) * (1 - step(a1, 8, 14))
    scale(1 - 0.95 * tint)

    # pots and paper screen: one own colour each, without the yellow light and the orange bounce from below
    pale = 1 - step(np.hypot(A, B), 18, 26)                      # not the red leaves or soil in front
    for area, ta7, tb7, amount in ((POTS[:1], -2.5, 10, 0.9), (POTS[1:2], 1.5, 8, 0.9), (POTS[2:], 1.5, 2.5, 0.9), (POT7, -4, 9, 0.9), (SCREEN[:1], 0, 1.2, 0.95)):
        m = fill(area, 0.5) * amount * step(L, 30, 42) * pale * (1 - step(-a1, 9, 14))
        if area[0] in POTS:
            m = m * (1 - step(L, 72, 78))                        # brighter than the pot = wall in the margin
        A += m * (ta7 - A)
        B += m * (tb7 - B)
    # purple light on the dark red wood (bench end, window frame)
    m = step(a1, 6, 10) * (1 - step(L, 35, 45)) * free
    B += m * np.maximum(0.3 * a1 - b1, 0)

    # yellow-green glow of the leaves on the white wall
    m = fill([[(780, 840), (930, 840), (930, 978), (780, 978)]], 2) * step(L, 74, 80) * (1 - step(np.hypot(A, B), 20, 32))
    A -= m * A
    B -= m * B

    # even out light patches: the wide light goes to one level, grain and board joints stay
    Lnew = lab[..., 0].copy()

    def spread(q, m, s):
        z = 0.25
        g = lambda v: cv2.GaussianBlur(cv2.resize(v, None, fx=z, fy=z, interpolation=cv2.INTER_AREA), (0, 0), s * k * z)
        return cv2.resize(g(q * m) / np.maximum(g(m), 1e-3), (w, h), interpolation=cv2.INTER_LINEAR)

    m = fill(GLOW) * (1 - fill(SCREEN + POTS, 0.4)) * (1 - step(np.hypot(A, B), 3, 8)) * step(L, 64, 78)
    Lnew -= 0.9 * m * (spread(Lnew, m, 5) - 82)

    m = fill(GLOW) * (1 - fill(SCREEN[:1] + POTS, 0.4)) * (1 - step(np.hypot(A, B), 3, 8))
    Lnew -= 0.8 * m * np.maximum(Lnew - 83, 0)                   # thin bright rims along rail and leaves

    m = fill(POTS, 0.5) * step(L, 72, 78) * (1 - step(np.hypot(a1, b1), 8, 14))
    A -= m * A
    B -= m * B
    Lnew -= 0.9 * m * np.maximum(Lnew - 82, 0)

    m = floor * step(L, 20, 40)
    x = np.arange(w, dtype=np.float32)[None] / k
    power = 0.35 + 0.47 * step(x, 650, 1000)
    base = spread(Lnew, m, 5)
    Lnew -= m * power * (base - 62)
    A += m * power * (12.8 - spread(A, m, 5))
    B += m * power * (26.5 - spread(B, m, 5))

    # bright floor left in the margin of the bench legs
    m = fill([], 0.4, [(q, u + 7) for q, u in LEGS]) * zone * step(Lnew, 72, 80)
    Lnew += m * (63 - Lnew)
    A += m * (12.8 - A)
    B += m * (26.5 - B)

    m = fill([], 0.4, JOINTS)
    Lnew -= 0.6 * m * np.maximum(Lnew - 62, 0)
    m = fill(TOP, 0.4) * (1 - fill(ON_TOP + POTS[2:], 0.4, JOINTS)) * step(L, 45, 55)
    Lnew -= 0.75 * m * np.maximum(spread(Lnew, m, 3) - 64, 0)
    A += 0.95 * m * np.maximum(10.5 - spread(A, m, 3), 0)
    B += 0.95 * m * np.maximum(32 - spread(B, m, 3), 0)

    m = fill(POT_SHADE, 1.0) * (1 - fill(ON_TOP, 0.4))
    Lnew += 0.7 * m * (67 - spread(Lnew, m, 2.5))                # shadow beside pot 7
    m = fill(POT7, 0.5) * step(L, 40, 50) * pale
    Lnew += 0.5 * m * (57 - spread(Lnew, m, 3))                  # stripes on pot 7

    # leaves: natural instead of neon green; veins and shine that lost all colour get a muted share of the green round them
    plant = cv2.dilate(masks["plant"].astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    plant = np.clip(full(cv2.GaussianBlur(plant, (0, 0), 1)), 0, 1) * (1 - basket) * (1 - fill(POTS + POT7, 0.5))
    a2, b2 = cv2.GaussianBlur(A, (0, 0), 1.0), cv2.GaussianBlur(B, (0, 0), 1.0)
    g = step(-a2, 5, 12) * step(b2, 4, 10)
    ga, gb = spread(A, g, 5), spread(B, g, 5)
    near = step(cv2.resize(cv2.GaussianBlur(cv2.resize(g, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), (0, 0), 3 * k / 4), (w, h), interpolation=cv2.INTER_LINEAR), 0.45, 0.75)
    dull = plant * near * (1 - step(np.hypot(a2, b2), 8, 20)) * (1 - step(a2, 4, 9)) * (1 - step(L, 80, 90))
    A += dull * 0.8 * (0.35 * ga - A)
    B += dull * 0.8 * (0.35 * gb - B)
    c2 = np.hypot(a2, b2)
    calm = np.where(c2 > 26, (26 + 0.65 * (c2 - 26)) / np.maximum(c2, 1e-3), 1)
    red = fill(RED, 1.5) * step(a2, 8, 16) * (1 - fill(POTS, 0.5))
    calm = 1 - (1 - calm) * np.maximum(g, 0.6 * red)
    A *= calm
    B *= calm

    # curtains: one faint warm grey like the clean part of the cloth; the left one also loses its dark lower part, folds stay
    cloth = fill(CURTAIN, 0.6) * (1 - fill(RAIL, 0.6)) * (1 - step(np.hypot(a2, b2), 6, 11)) * (1 - full(masks["stairs"].astype(np.float32))) * (1 - step(L, 86, 94))
    A += 0.9 * cloth * (0.2 - A)
    B += 0.9 * cloth * (1.4 - B)
    m = fill(CURTAIN[:1], 0.6) * (1 - fill(RAIL, 1.0)) * (1 - step(np.hypot(a2, b2), 6, 11))
    base = spread(Lnew, m, 6)
    column = (base * m).sum(0, keepdims=True) / np.maximum(m.sum(0, keepdims=True), 1)
    Lnew += 0.7 * m * (column + 2 - base)

    out = np.clip(cv2.cvtColor(np.dstack([Lnew, A, B]).astype(np.float32), cv2.COLOR_LAB2BGR) * 255 + 0.5, 0, 255).astype(np.uint8)
    out = np.where(((np.abs(A - lab[..., 1]) + np.abs(B - lab[..., 2]) + np.abs(Lnew - lab[..., 0])) < 0.02)[..., None], img, out)
    cv2.imwrite(str(HERE / "02_final.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 98, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])

    # overlay: model masks | what is really corrected | depth | strength by distance to the window
    size = (1176, 784)
    small = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    col = dict(window=(255, 0, 255), wall=(255, 160, 0), ceiling=(255, 255, 0), floor=(0, 140, 255), sofa=(60, 60, 255), lamp=(0, 255, 255), plant=(0, 200, 0), stairs=(160, 0, 120))
    one = small.copy()
    for g, v in col.items():
        m = cv2.resize(masks[g].astype(np.uint8) * 255, size) > 127
        one[m] = (0.45 * small[m] + 0.55 * np.array(v)).astype(np.uint8)
    for i, (g, v) in enumerate(col.items()):
        cv2.rectangle(one, (12 + 142 * i, 752), (150 + 142 * i, 778), v, -1)
        cv2.putText(one, g, (20 + 142 * i, 771), 0, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    two = small * 0.45
    two[..., 0] += 140 * cv2.resize(white, size, interpolation=cv2.INTER_AREA)
    two[..., 2] += 140 * cv2.resize(blue, size, interpolation=cv2.INTER_AREA)
    moved = np.hypot(A - lab[..., 1], B - lab[..., 2]) * (1 - white) * (1 - blue)
    two[..., 1] += 140 * cv2.resize(step(moved, 1, 5), size, interpolation=cv2.INTER_AREA)
    heat = lambda q, cm: cv2.applyColorMap(cv2.resize((255 * (q - q.min()) / np.ptp(q)).astype(np.uint8), size), cm)
    tiles = [one, two.clip(0, 255).astype(np.uint8), heat(disp, cv2.COLORMAP_INFERNO), heat(weight, cv2.COLORMAP_VIRIDIS)]
    for q, name in zip(tiles, ("1 Masks", "2 Corrected: blue = white surfaces, red = floor sheen, green = objects", "3 Depth (bright = near camera)", "4 Strength (yellow = near window)")):
        cv2.putText(q, name, (14, 34), 0, 0.9, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(q, name, (14, 34), 0, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(HERE / "02_overlay.jpg"), np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]), [cv2.IMWRITE_JPEG_QUALITY, 93])


if __name__ == "__main__":
    main()
