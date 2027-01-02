"""kitchen 2.jpg: takes the yellow cast off white things only. LAB a/b to 0 inside the mask, L never, nothing outside the mask.

Walls, beam, wood, floor, stone worktop, tiles and steel stay. Outlines are measured by hand (coordinates of a 2352 px wide copy).
Writes masks/kitchen2_mask.jpg, kitchen2_final.jpg, kitchen2_compare.jpg and the copies in final/ and compare/.
"""
import shutil
from pathlib import Path

import cv2
import numpy as np

from room08_categories import guided

HERE = Path(__file__).parent
W, H = 2976, 1984
K = W / 2352
WHITE = {
    "ceiling left": [(0, 166), (500, 243), (1000, 322), (1150, 345), (1300, 371), (1413, 391), (1200, 441), (1100, 466), (1020, 488), (850, 522), (691, 549), (640, 560), (575, 558), (452, 552), (310, 520), (0, 501)],
    "ceiling right": [(1207, 0), (1270, 49), (1300, 75), (1400, 159), (1500, 243), (1601, 327), (1685, 402), (1702, 417), (1999, 379), (2301, 342), (2301, 0)],
    "upper cabinet": [(1556, 468), (1940, 409), (2022, 432), (2021, 440), (2001, 454), (1997, 457), (1996, 833), (1929, 834), (1584, 831), (1581, 487), (1564, 476)],
    "window right": [(2005, 486), (2020, 486), (2014, 540), (2006, 552), (2006, 562), (2030, 572), (2050, 560), (2095, 572), (2095, 724), (2311, 718), (2311, 1017), (2005, 995), (2005, 957), (1990, 955), (1990, 947), (2005, 946)],
    "window middle": [(786, 651), (940, 633), (942, 989), (893, 994), (896, 1020), (789, 1001), (783, 978), (787, 976)],
    "glass doors": [(1000, 624), (1407, 568), (1411, 569), (1414, 1008), (1362, 1013), (1216, 968), (1071, 980), (1003, 986)],
    "back door": [(430, 653), (645, 657), (652, 1020), (633, 1040), (448, 996), (430, 996)],
    "cupboard under stairs": [(0, 868), (78, 868), (84, 1166), (66, 1167), (65, 1197), (0, 1203)],
    "skirting": [(68, 1167), (193, 1154), (236, 1167), (236, 1179), (193, 1185), (68, 1199)],
    "drawers": [(1255, 1120), (1418, 1098), (1587, 1073), (1636, 1071), (1782, 1097), (1782, 1210), (1746, 1205), (1597, 1175), (1450, 1152)],
    "cabinet right": [(2077, 1124), (2308, 1154), (2308, 1568), (2196, 1568), (2075, 1541)],
    "island": [(1219, 1374), (1320, 1405), (1440, 1444), (1466, 1444), (1970, 1283), (1971, 1568), (1216, 1568)],
    "stairwell ceiling": [(0, 501), (310, 517), (325, 549), (0, 529)],
    "fan blade thin": [(214, 557), (310, 536), (322, 540), (216, 559)],
    "fan blades": [(144, 528), (290, 526), (310, 535), (144, 533)],
    "fan motor": [(302, 500), (383, 507), (380, 525), (356, 552), (325, 552), (304, 525)],
    "fan blade right": [(362, 533), (403, 537), (453, 560), (448, 568), (423, 567), (366, 546)],
    "star": [(638, 571), (648, 585), (661, 583), (663, 600), (679, 600), (683, 612), (676, 625), (663, 625), (662, 645), (650, 643), (645, 659), (641, 655), (644, 612), (632, 588)],
    "speaker small": [(689, 632), (738, 633), (737, 675), (727, 682), (689, 681)],
    "speaker": [(1433, 513), (1483, 509), (1486, 582), (1437, 591)],
    "switch": [(969, 865), (994, 866), (994, 896), (969, 895)],
    "switch stairs": [(347, 834), (362, 835), (361, 859), (347, 858)],
    "poster": [(1501, 811), (1583, 811), (1583, 896), (1500, 892)],
    "socket": [(1869, 913), (1913, 915), (1913, 965), (1869, 962)],
}
STAIRS = [(0, 498), (520, 948), (520, 996), (400, 996), (235, 1000), (175, 948), (0, 803)]     # light things in it only: wall and carpet are dark
OWN = [   # glass, TV, sign, handles
    [(2095, 480), (2311, 480), (2311, 717), (2095, 723)], [(2082, 742), (2311, 735), (2311, 928), (2082, 921)],
    [(837, 679), (925, 669), (926, 822), (837, 822)], [(829, 829), (926, 829), (926, 982), (829, 969)],
    [(1040, 681), (1159, 669), (1160, 975), (1040, 979)], [(1211, 660), (1360, 649), (1362, 1014), (1212, 1014)],
    [(1371, 603), (1566, 574), (1574, 635), (1583, 635), (1583, 751), (1391, 759)], [(514, 746), (560, 746), (560, 762), (514, 762)],
]
METAL = [   # handles: only the dark metal stays
    [(1490, 1117), (1527, 1110), (1528, 1130), (1491, 1137)], [(1686, 1106), (1731, 1112), (1731, 1133), (1687, 1127)], [(2158, 1169), (2223, 1177), (2222, 1201), (2158, 1192)],
    [(1849, 1348), (1903, 1332), (1903, 1369), (1849, 1387)], [(1592, 1441), (1666, 1421), (1666, 1462), (1592, 1486)],
]
KNOBS = [(2287, 1299, 11), (1760, 1205, 8), (1723, 799, 8), (1755, 798, 8)]
KNIVES = [[(1737, 930), (1756, 930), (1756, 992), (1740, 992)], [(1769, 910), (1792, 910), (1792, 974), (1772, 974)], [(1836, 900), (1863, 900), (1863, 967), (1842, 967)]]     # white knife handles
STEPS = [(0, 690), (16, 694), (34, 706), (102, 767), (167, 821), (232, 879), (295, 931), (353, 978), (369, 996), (0, 1000)]      # below the top line of the stair skirting: no wall here
CHAIRS = [(130, 930), (1230, 930), (1230, 1210), (130, 1210)]
LABEL = [(1590, 1514), (1648, 1492), (1650, 1514), (1594, 1536)]


def area(pts):
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.round(np.array(pts) * K * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    return m.astype(np.float32) / 255


def build(lab):
    L = lab[..., 0]
    m = np.max([area(p) for p in WHITE.values()], axis=0)
    fine = cv2.GaussianBlur(L, (0, 0), 0.8)
    x = np.arange(W, dtype=np.float32)[None] / K
    wall = np.interp(x, [0, 180, 300, 430], [28, 34, 42, 45])      # the wall behind the rail gets lighter to the right
    limit = np.where(area(STEPS) > 0.5, 24, wall)
    m = np.maximum(m, area(STAIRS) * np.clip((fine - limit) / 6, 0, 1))
    for p in KNIVES:
        m = np.maximum(m, area(p) * np.clip((fine - 29) / 5, 0, 1))
    for p in OWN:
        m *= 1 - area(p)
    metal = np.zeros((H, W), np.uint8)
    for p in METAL:
        cv2.fillPoly(metal, [np.round(np.array(p) * K).astype(np.int32)], 255)
    for cx, cy, r in KNOBS:
        cv2.circle(metal, (round(cx * K), round(cy * K)), round(r * K), 255, -1)
    m *= 1 - (metal > 0) * np.clip((30 - fine) / 8, 0, 1)
    chairs = area(CHAIRS) > 0.5
    dark = cv2.morphologyEx((L < np.where(chairs, 19, 8)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))      # chairs, pot rack, hinges; shadows on white stay in
    m *= 1 - cv2.GaussianBlur(dark.astype(np.float32), (0, 0), 0.8)
    paper = cv2.dilate(fine, np.ones((15, 15), np.uint8))
    m *= 1 - area(LABEL) * np.clip((paper - 7 - L) / 6, 0, 1)      # the red print on the label stays
    hard = (m > 0.5).astype(np.uint8)
    band = cv2.dilate(hard, np.ones((7, 7))) - cv2.erode(hard, np.ones((7, 7)))
    m = np.where(band > 0, guided(L / 100, m.astype(np.float32), 4), m)
    return np.clip((m - 0.05) / 0.9, 0, 1).astype(np.float32)


def main():
    for folder in ("masks", "final", "compare"):
        (HERE / folder).mkdir(exist_ok=True)
    img = cv2.imread(str(HERE / "kitchen 2.jpg"))
    lab = cv2.cvtColor(img.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    m = build(lab)
    new = lab.copy(); new[..., 1:] *= 1 - m[..., None]
    out = np.clip(np.round(cv2.cvtColor(new, cv2.COLOR_LAB2BGR) * 255), 0, 255).astype(np.uint8)
    out[m == 0] = img[m == 0]
    cv2.imwrite(str(HERE / "masks/kitchen2_mask.jpg"), (m * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 96])
    final = HERE / "kitchen2_final.jpg"
    cv2.imwrite(str(final), out, [cv2.IMWRITE_JPEG_QUALITY, 98, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
    shutil.copy(final, HERE / "final" / final.name)
    pair = []
    for p, t in ((img, "BEFORE"), (out, "AFTER")):
        s = cv2.resize(p, (1400, 933), interpolation=cv2.INTER_AREA); head = np.full((60, 1400, 3), 255, np.uint8)
        cv2.putText(head, t, (20, 43), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (30, 30, 30), 2, cv2.LINE_AA); pair.append(np.vstack([head, s]))
    cmp = HERE / "kitchen2_compare.jpg"
    cv2.imwrite(str(cmp), np.hstack([pair[0], np.full((993, 12, 3), 255, np.uint8), pair[1]]), [cv2.IMWRITE_JPEG_QUALITY, 94])
    shutil.copy(cmp, HERE / "compare" / cmp.name)

    saved = cv2.cvtColor(cv2.imread(str(final)).astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    print("mask share %.1f%%, pixels changed outside the mask: %d" % (100 * m.mean(), int((out != img).any(2)[m == 0].sum())))
    for n, (x, y) in {"ceiling left": (400, 320), "ceiling right": (1900, 150), "upper cabinet": (1660, 650), "back door": (540, 850), "glass door frame": (1390, 850), "island": (1870, 1500), "wall": (1100, 520), "beam": (1000, 150), "floor": (100, 1400), "wood table": (480, 1060), "worktop": (1500, 1250)}.items():
        q = np.s_[int((y - 10) * K):int((y + 10) * K), int((x - 10) * K):int((x + 10) * K)]
        print(f"{n:17s}", *(np.median(i[q].reshape(-1, 3), 0).round(1) for i in (lab, saved)))


if __name__ == "__main__":
    main()
