"""Tight masks per photo (from the living room script): hand polygons + colour limits + soft edges.

    python living_mask.py 07    # writes masks/07_mask.jpg (blue: white surfaces, green: floor, purple: painted wall)

Polygons are in coordinates of an 1800 px wide copy of the photo. Each area: (kind, colour limit, polygon).
"""
import sys

import cv2
import numpy as np

from living_fix import H, HERE, W, poly, smooth
from living_spill import blur_inside

ROOT = HERE.parent
AREAS = {
    "02": [
        ("white", 20, [(0, 0), (1492, 0), (1492, 388), (1005, 446), (936, 456), (934, 748), (890, 745), (790, 750), (640, 760), (635, 817), (530, 836), (372, 862), (372, 640), (0, 655)]),
        ("white", 20, [(1492, 0), (1800, 0), (1800, 364), (1640, 371), (1548, 382), (1548, 480), (1800, 457), (1800, 500), (1548, 507), (1548, 622), (1800, 627), (1800, 662), (1548, 648),
                       (1548, 770), (1800, 812), (1800, 872), (1548, 801), (1548, 918), (1800, 1027), (1800, 1140), (1548, 962), (1548, 1070), (1800, 1165), (1800, 1200), (1340, 1200), (1492, 1128)]),
        ("shine", 0, [(560, 1200), (560, 850), (640, 822), (683, 815), (780, 800), (870, 805), (960, 835), (1030, 848), (1085, 860), (1125, 880), (1130, 866),
                      (1232, 895), (1330, 912), (1492, 947), (1492, 1128), (1340, 1200)]),
        ("lamp wood", 0, [(108, 912), (240, 882), (372, 855), (400, 868), (520, 842), (640, 822), (683, 815), (780, 800), (870, 805), (960, 835), (1030, 848), (1085, 860), (1125, 880),
                          (1130, 866), (1232, 895), (1330, 912), (1492, 947), (1492, 1128), (1340, 1200), (159, 1200), (151, 1152), (131, 1110), (112, 1078), (118, 1000), (122, 912)]),
        ("curtain", 0, [(936, 458), (1005, 449), (1005, 755), (936, 748)]), ("curtain", 0, [(1630, 375), (1780, 368), (1780, 458), (1630, 470)]),
        ("curtain", 0, [(1630, 505), (1735, 503), (1735, 624), (1630, 623)]), ("curtain", 0, [(1648, 652), (1700, 655), (1700, 795), (1652, 784)]),
        ("curtain", 0, [(1651, 824), (1728, 846), (1728, 994), (1654, 960)])],
    "06": [
        ("gloss", 1, [(0, 38), (20, 67), (40, 102.5), (60, 135.5), (80, 166), (100, 200), (120, 233), (139, 262), (165.5, 301), (165, 310.5), (163, 309), (163, 366), (150, 356), (110, 356), (111, 345), (99, 333.7), (79, 311.7), (59, 289.7),
                       (39, 266.7), (19, 246.7), (0, 227)]),      # glossy white wall of the neighbour: sky and orange roof mirror in it
        ("exact", 1, [(702.3, 398), (702.3, 504.2), (712.7, 504.2), (713.5, 520), (722, 520), (732, 521), (732, 627.5), (745, 628), (745, 440), (716, 440), (716, 401), (708, 401), (706, 394)]),      # wall and frame beside the brick
        ("exact", 1, [(721.2, 632.6), (733, 628), (900, 636.5), (1085, 647.5), (1270, 656), (1463, 666), (1463, 681), (1444.5, 687), (1400, 684), (1350, 679), (1285, 675.2), (1250, 673.4), (1200, 670.3), (1130, 665.4), (1085, 662),
                       (1000, 656.8), (950, 652.8), (920, 649.8), (900, 647.7), (850, 644.3), (800, 639.8), (730, 635.1), (721.2, 633.4)]),      # window sill
        ("white", 14, [(500, 0), (1800, 0), (1800, 1200), (1605, 1200), (1465, 1140), (1465, 690), (722, 632), (735, 630), (735, 521), (706, 505), (703, 395), (465, 362), (458, 190)]),
        ("exact", 1, [(1006, 945), (1036, 963), (1006, 973)]), ("stone", 18, [(765, 920), (905, 900), (1004, 941), (1036, 962), (1080, 986), (1105, 1001), (1140, 1019), (1185, 1044), (1230, 1065), (1262, 1082), (1340, 1119), (1420, 1156), (1428, 1160), (1436, 1163), (1436, 1170), (1428, 1175), (1425, 1183), (1415, 1190), (1403, 1200), (1135, 1200), (930, 1045)]),
        ("exact", 1, [(222, 1200), (250, 1190), (300, 1177), (350, 1160), (400, 1143), (450, 1122), (500, 1100), (520, 1091), (540, 1082.5), (560, 1073), (590, 1061.5), (593, 1061), (596.5, 1078), (600, 1120), (603, 1160), (607.5, 1200)]),      # white chairs, measured at full size
        ("exact", 1, [(538.5, 1012), (560, 1008), (566, 1008), (577, 1066), (534, 1085), (536, 1060)]),
        ("exact", 1, [(135, 1115.5), (190, 1101), (250, 1084), (300, 1070), (350, 1056), (400, 1043), (450, 1030), (500, 1017), (513, 1013), (520, 1090.5), (490, 1104), (487, 1085), (482, 1081.5), (470, 1085), (455, 1091),
                       (430, 1104), (400, 1118), (350, 1135), (300, 1153), (250, 1170), (200, 1186), (190, 1190), (181, 1200), (130, 1200), (130, 1170), (133, 1140)]),
        ("white", 20, [(326, 809), (432, 798), (437, 800), (441, 849), (326, 866)]), ("exact", 1, [(18.7, 1200), (31, 1180), (36, 1171.5), (39, 1143.5), (62.2, 1136), (110.4, 1123.3), (121.3, 1120), (124.4, 1143.8), (127.5, 1175), (129.4, 1200)]),
        ("exact", 1, [(463, 330), (463, 363), (470, 364.7), (500, 368.6), (550, 375.8), (600, 382.8), (650, 391.2), (700, 398.3), (706, 392), (706, 330)])],      # lower edge of the balcony, orange from the roof
    "07": [
        ("white", 120, [(0, 0), (1800, 0), (1800, 122), (1740, 138.5), (1684, 158), (1683, 345), (1603, 357), (1603, 390), (1360, 425), (1280, 438), (1280, 418), (1056, 347),
                       (897, 393), (735, 360), (735, 322), (180, 186), (173, 240), (0, 203)]),
        ("white", 27, [(897, 393), (1056, 347), (1280, 418), (1280, 640), (1230, 640), (1000, 655), (897, 645)]),
        ("panel", 30, [(1061, 700), (1226, 676), (1226, 930), (1062, 1013)]), ("white", 12, [(735, 648), (893, 660), (896, 918), (748, 846), (735, 847)]),
        ("white", 60, [(735, 640), (897, 640), (990, 643), (985, 651), (895, 657), (893, 660), (735, 648)]),      # worktop, orange from the wall lamp
        ("white", 30, [(174, 188), (181, 187), (735, 323), (735, 847), (610, 878), (609.5, 899), (604, 900), (603, 480), (430, 463), (430.5, 943), (424, 944.5), (413, 922), (155, 984), (159, 957), (174, 953)]),      # tall cabinets
        ("white", 12, [(52, 666), (173, 662), (174, 953), (159, 957), (155, 984), (110, 1200), (0, 1200), (0, 680), (52, 680)]),      # counter and cabinets on the left
        ("cold floor", 0, [(110, 1200), (155, 984), (413, 922), (424, 944.5), (430.5, 943), (604, 900), (609.5, 899), (610, 878), (748, 846), (897, 919), (897, 1060), (1060, 1157), (1062, 1013), (1226, 930), (1337, 960),
                      (1338, 758), (1364, 750), (1364, 713), (1380, 717), (1520, 728), (1603, 735), (1603, 825), (1683, 837), (1683, 1008), (1697, 1010), (1697, 1055), (1800, 1090), (1800, 1200)])],      # painted walls, the panel behind the lamp and the curtain are not touched (user)
    "08": [
        ("white", 32, [(0, 0), (315, 0), (690, 345), (575, 362), (400, 265), (0, 281)]),
        ("white", 42, [(0, 281), (399, 265), (399, 838), (240, 837), (0, 910)]),
        ("white", 22, [(399, 265), (575, 362), (575, 668), (600, 690), (560, 838), (399, 838)]),
        ("white", 26, [(575, 362), (690, 345), (736, 348), (732, 320), (732, 0), (1135, 0), (1150, 790), (1080, 800), (1080, 862), (952, 862), (950, 838), (840, 835), (840, 745), (715, 742), (715, 712),
                       (660, 712), (600, 690), (575, 668)]),
        ("white", 32, [(470, 0), (732, 0), (732, 320), (640, 215)]), ("white", 32, [(315, 0), (470, 0), (640, 215), (735, 320), (735, 350), (690, 345)]),
        ("exact", 1, [(1309, 0), (1358.5, 0), (1358.5, 1045), (1335, 1045), (1334, 1014.5), (1309, 1014.5)]),      # grey steel post with blue and orange patches; the curtain is neutral already and stays out
        ("floor", 0, [(735, 888), (842, 880), (845, 838), (950, 838), (952, 862), (1190, 895), (1203, 874), (1308.5, 989), (1308.5, 1015), (1335, 1046), (1470, 1200), (708.5, 1200), (700.5, 1066)]),
        ("floor", 0, [(688, 1110), (677, 1135), (677, 1200), (696, 1200)])],
    "09": [
        ("white", 60, [(0, 0), (1800, 0), (1800, 300), (1303, 373), (1303, 468), (1250, 474), (1250, 492), (1166, 501), (1022, 503), (1022, 490), (837, 443), (687, 465), (515, 433), (515, 408), (0, 298)]),
        ("white", 27, [(687, 465), (837, 443), (1022, 490), (1022, 735), (837, 745), (780, 735), (687, 712)]),
        ("white", 48, [(515, 740), (560, 708), (690, 712), (850, 735), (960, 735), (830, 770), (690, 802), (515, 752)]),
        ("white", 12, [(515, 752), (690, 802), (687, 1013), (525, 940), (515, 940)]), ("panel", 44, [(847, 868), (968, 830), (968, 990), (847, 1103)]),
        ("white", 10, [(1022, 505), (1078, 505), (1078, 640), (1070, 725), (1065, 634), (1022, 630)]),
        ("floor", 0, [(0, 1147), (105, 1107), (118, 1137), (365, 1032), (365, 1000), (525, 942), (687, 1013), (687, 1200), (845, 1200), (845, 1103), (968, 990), (1068, 1002), (1068, 778),
                      (1085, 745), (1215, 745), (1250, 790), (1250, 838), (1303, 840), (1303, 1010), (1313, 1012), (1313, 1060), (1520, 1095), (1800, 1130), (1800, 1200), (0, 1200)]),
        ("mint", 0, [(1303, 373), (1800, 300), (1800, 760), (1313, 718), (1313, 1012), (1303, 1012)])],
}
METAL = {}
SHADE = {"02": [(173, 381), (200, 377), (230, 376), (286, 380), (338, 389), (376, 400), (389, 408), (389, 490), (340, 495), (280, 494), (220, 489), (173, 477)]}   # black cloth, lit red by its own lamp
LINES = {   # thin things in front of the floor: (line, width)
    "02": [([(350, 440), (350, 1040)], 14), ([(284, 360), (310, 361), (455, 367), (463, 371), (468, 381), (469, 456), (465, 463), (362, 436), (354, 440)], 9), ([(286, 358), (288, 382)], 13), ([(636, 765), (640, 830), (675, 843), (683, 835), (683, 765)], 6), ([(870, 765), (868, 838), (875, 843), (915, 828), (922, 815)], 6), ([(780, 780), (780, 832)], 5),
           ([(1037, 790), (1040, 880), (1045, 887), (1080, 870), (1085, 852)], 6), ([(1124, 825), (1124, 910), (1135, 928), (1225, 928), (1232, 905), (1232, 825)], 10)],
    "07": [([(1597, 746), (1575, 806)], 5), ([(1600, 755), (1590, 788)], 4), ([(1581, 786), (1603, 787)], 3), ([(1600, 800), (1591, 840)], 9), ([(1385, 725), (1432, 725)], 7), ([(1452, 739), (1510, 739)], 7)],
    "08": [([(454, 806), (454, 712), (457, 701), (465, 695), (490, 692)], 6)],      # lamp stand
    "09": [([(903, 915), (914, 1198)], 14), ([(955, 910), (992, 1155)], 13), ([(1000, 855), (1012, 1120)], 12), ([(1038, 850), (1065, 1060)], 12), ([(1610, 1065), (1560, 1190)], 14), ([(1655, 1085), (1690, 1197)], 24)],
}
KEEP = {   # own colour, light sources and views: never touched
    "02": [[(173, 381), (200, 377), (230, 376), (286, 380), (338, 389), (376, 400), (388, 408), (388, 490), (340, 495), (280, 494), (220, 489), (173, 477)], [(712, 712), (928, 700), (906, 750), (700, 750)], [(1000, 1172), (1022, 1168), (1090, 1200), (995, 1200)],
           [(1478, 1025), (1492, 1025), (1492, 1052), (1478, 1050)], [(416, 850), (430, 840), (470, 833), (510, 831), (529, 838), (528, 890), (523, 932), (505, 943), (470, 948), (438, 946), (418, 939), (415, 895)],
           [(1334, 905), (1410, 905), (1412, 947), (1400, 962), (1372, 969), (1342, 961), (1329, 945)]],
    "06": [[(745, 432), (909, 367), (909, 615), (745, 613)], [(934, 352), (1232, 228), (1232, 619), (934, 616)], [(1277, 202), (1463, 125), (1463, 622), (1277, 618)],
           [(1577, 118), (1800, 32), (1800, 684), (1577, 672)], [(1596, 618), (1644, 618), (1644, 655), (1596, 655)], [(904, 880), (1006, 885), (1005, 945), (1004, 960), (1002, 976), (1000, 987), (996, 994), (990, 998), (984, 1001), (975, 1004), (965, 1005), (955, 1005), (945, 1004), (935, 1002), (925, 999), (919, 994), (914, 989), (911, 984), (909, 977), (907, 969), (905, 958)],
           [(332, 828), (335, 823), (349, 822), (354, 825), (362, 829), (350, 831), (340, 833), (333, 831)], [(320, 841), (336, 841), (342, 847), (346, 851), (335, 849), (322, 846)]],      # two leaves in front of the chair
    "07": [[(609, 530), (731, 535), (731, 666), (609, 672)], [(0, 582), (12, 584), (18, 595), (18, 608), (51, 608), (51, 672), (32, 682), (0, 682)], [(0, 727), (66, 724), (40, 748), (0, 777)],      # oven, coffee machine, red reflection
           [(1741, 490), (1745, 483), (1748, 483), (1752, 490), (1755, 491), (1755, 498), (1757, 576), (1760, 580), (1768, 586), (1769, 613), (1733, 613), (1735, 585), (1741, 580), (1745, 576), (1743, 498), (1741, 494)],
           [(1792, 480), (1795, 475), (1798, 480), (1799, 500), (1800, 580), (1800, 613), (1760, 613), (1762, 606), (1774, 605), (1773, 585), (1782, 579), (1786, 510), (1791, 490)],
           [(769, 593), (797, 592), (797, 643), (769, 645)], [(810, 625), (813, 616), (820, 610), (833, 610), (836, 615), (848, 623), (850, 625), (846, 633), (838, 639), (826, 641), (815, 634)], [(828, 468), (838, 468), (840, 484), (828, 484)],      # candles, knives, bowl, bulb
           [(1553, 728), (1573, 741), (1562, 786), (1553, 786)], [(1241, 363), (1250, 361), (1300, 350), (1350, 339.5), (1400, 328.5), (1427, 322), (1430, 326), (1451, 349), (1471, 365), (1468, 368), (1430, 376.5), (1400, 382.5), (1360, 390.5), (1353, 392.5), (1303, 398.5), (1242, 365)], [(910, 466), (1037, 437), (1037, 607), (910, 606)], [(937, 585), (968, 585), (968, 655), (937, 655)],
           [(1118, 645), (1228, 639), (1216, 722), (1196, 767), (1140, 783), (1085, 770), (1061, 750), (1061, 737), (1115, 740)],
           [(1236, 636), (1328, 631), (1307, 735), (1252, 753), (1208, 746), (1228, 700)]],
    "08": [[(669, 409), (708, 409), (707, 440), (699, 449), (680, 449), (671, 440)], [(687, 300), (695, 300), (697, 410), (688, 410)], [(685, 448), (694, 448), (693, 494), (685, 494)]],      # plant pot, its rope and tassel; the rest is in things()
    "09": [[(893, 832), (905, 812), (988, 777), (973, 868), (961, 905), (905, 921), (843, 912), (843, 898), (860, 854), (893, 850)],
           [(995, 468), (1050, 460), (1058, 447), (1090, 442), (1125, 447), (1134, 455), (1166, 478), (1080, 494)], [(700, 534), (820, 523), (820, 679), (700, 673)], [(726, 672), (757, 672), (757, 730), (726, 730)],
           [(625, 750), (712, 734), (845, 750), (775, 777)], [(1601, 425), (1800, 405), (1800, 590), (1603, 590)], [(1778, 688), (1800, 688), (1800, 750), (1778, 750)],
           [(555, 652), (586, 652), (586, 731), (555, 731)], [(597, 692), (640, 692), (640, 722), (597, 722)]],
}


def outline(pts):
    """Polygon with parts of a pixel (poly rounds to whole ones)."""
    m = np.zeros((H * 4, W * 4), np.uint8)
    cv2.fillPoly(m, [np.round(np.array(pts) * 4).astype(np.int32)], 1)
    return cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)


def stools(size):
    """Photo 07: the two bar stools (0..1), from room07_stools.py; without the shadow at the right foot."""
    m = cv2.imread(str(ROOT / "room07_work/stools.png"), cv2.IMREAD_GRAYSCALE)
    cv2.fillPoly(m, [np.round(np.array([(1305, 1003), (1325, 1004.5), (1338, 1010.5), (1342, 1030), (1305, 1030)]) * 2).astype(np.int32)], 0)
    return cv2.resize(m.astype(np.float32) / 255, size, interpolation=cv2.INTER_AREA if size[0] < 3600 else cv2.INTER_LINEAR)


def things(size):
    """Photo 08: chairs, sofa, throw, cushion, lamp, candle, painting and stove glass (0..1), from room08_things.py."""
    m = cv2.imread(str(ROOT / "room08_work/things.png"), cv2.IMREAD_GRAYSCALE)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))      # dark seams inside
    n, lab, stat, _ = cv2.connectedComponentsWithStats((m > 127).astype(np.uint8))
    small = np.isin(lab, [i for i in range(1, n) if stat[i, cv2.CC_STAT_AREA] < 2500])      # specks on the side table, switch and door handle
    m[cv2.dilate(small.astype(np.uint8), np.ones((5, 5))) > 0] = 0
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return cv2.resize(m.astype(np.float32) / 255, size, interpolation=cv2.INTER_AREA if size[0] < 3600 else cv2.INTER_LINEAR)


def masks(name, lab):
    """[(kind, mask 0..1)], together never more than 1."""
    L, a, b = (cv2.GaussianBlur(c, (0, 0), 0.6) for c in cv2.split(lab))
    c = np.hypot(a, b)
    if name == "03":
        return photo03()
    if name == "05":
        return correct05(lab)
    def line(jobs):
        m = np.zeros((H, W), np.uint8)
        for q, t in jobs:
            cv2.polylines(m, [np.array(q, np.int32)], False, 1, t)
        return cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.5)
    metal = line(METAL.get(name, []))
    keep = np.maximum(np.max([poly(p, 0.5) for p in KEEP[name]], axis=0), line(LINES.get(name, [])))
    if name == "07":
        keep = np.maximum(keep, stools((W, H)))
    if name == "08":
        keep = np.maximum(keep, things((W, H)))
    used, out = metal.copy(), [("metal", metal)] if metal.any() else []
    if name in SHADE:                                 # only the dark cloth: not the lit inside, not the stand in front of it
        m = poly(SHADE[name], 0.5) * (1 - smooth(L, 40, 52)) * np.maximum(1 - line(LINES[name]), smooth(a, 3, 7))   # red threads right beside the stand too
        out.append(("shade", m)); used = np.maximum(used, m)
    for kind, lim, pts in AREAS[name]:
        if kind == "floor":
            hi = {"09": 5, "07": 6}.get(name, 0)                 # its dark corners are a little brown in the photo
            own = np.maximum(smooth(a, 7 + hi, 11 + hi), smooth(b, 9 + hi, 13 + hi))
        elif kind == "shine":                             # wood floor: only where the window light took its warmth
            wood = np.maximum.reduce([smooth(-a, 2, 5) * smooth(b, 4, 9), smooth(a, 22, 28), 1 - smooth(L, 30, 40)])
            clean = ((poly(pts, 0.5) > 0.9) & (wood < 0.1) & (keep < 0.1)).astype(np.float32)
            own = np.maximum(wood, smooth(blur_inside(b, clean, 4), 2, 8))      # cold light only; pale warm sheen stays out
        elif kind == "mint":
            own = np.max([smooth(a, 0, 4), smooth(b, 5, 9), 1 - smooth(L, 50, 58)], axis=0)
        elif kind == "cold floor":                        # only the blue window light; the clean floor (a 1.4, b 3.1) stays
            own = np.maximum(smooth(a, 13, 17), smooth(b, 15, 19))
            clean = ((poly(pts, 0.5) > 0.9) & (own < 0.1) & (keep < 0.1)).astype(np.float32)
            cold = 1 - smooth(blur_inside(b, clean, 3), -2, 1)
            big = cv2.morphologyEx(((cold > 0.5) & (clean > 0)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7)))
            far = cv2.distanceTransform(1 - big, cv2.DIST_L2, 5)
            own = np.maximum(own, smooth(far, 5, 75))         # very wide edge: the shift itself already ends at 0 where the floor is clean
        elif kind == "mint wall":                         # whole painted wall; lamp, cord and socket stay
            own = 1 - smooth(L, 52, 62)
            if not lim:
                own = np.maximum(own, smooth(a, -7, -4))
        elif kind == "niche":                             # wall lit by its own lamp; flowers and black things stay
            own = np.maximum.reduce([1 - smooth(L, 40, 50), smooth(b, 32, 40), smooth(-b, 2, 5)])
        elif kind == "gloss":                             # red leaves and their stem in front of it
            own = np.maximum(smooth(a - b, 5, 10) * smooth(a, 8, 13), smooth(-a, 9, 13))
            own[:334] = 0                                 # no leaves up there, only the red line under the eave
        elif kind == "stone foot":
            own = np.maximum(smooth(c, 24, 30), 1 - smooth(L, 34, 44))
        elif kind == "lamp wood":                         # wood lit orange by the lamp; clean wood has b 21
            own = np.maximum.reduce([1 - smooth(b, 4, 12), smooth(-a, 0, 4)])
            low = blur_inside(b, ((poly(pts, 0.5) > 0.9) & (own < 0.1) & (keep < 0.1)).astype(np.float32), 3)
            own = np.maximum(own, 1 - smooth(low, 22, 30))
        elif kind == "curtain":                           # only its blue and purple patches, the grey cloth stays
            own = np.maximum.reduce([smooth(-a, 4, 8) * smooth(b, 0, 5), smooth(b, 6, 10), smooth(cv2.GaussianBlur(b, (0, 0), 2), -1.5, 1.5)])
        else:
            own = np.maximum(smooth(c, lim * 0.85, lim), smooth(-a, 7, 10) * smooth(b, 2, 6))          # leaves
            own = np.maximum(own, (1 - smooth(L, 36, 46)) * smooth(c, 7, 11))                          # dark coloured things
            if kind == "stone":
                own = np.maximum(own, smooth(-a, 4, 7))
            if kind == "panel":                           # black stools in front of it
                own = np.maximum(own, 1 - smooth(L, 22, 34))
        m = np.minimum((outline(pts) if kind == "exact" else outline(pts) * (1 - own) if kind == "gloss" else poly(pts, 0.5) * (1 - own)) * (1 - keep), 1 - used)
        used += m
        out.append((kind, m.astype(np.float32)))
    return out


def photo03():
    """Photo 03 has finished SAM masks: use those; on the floor only where the light is off its average colour."""
    import json
    sys.path.insert(0, str(ROOT))
    import cast_delta as c
    lab = c.to_lab(cv2.resize(cv2.imread(str(ROOT / "03_true.jpg")), (c.W, c.H), interpolation=cv2.INTER_AREA))
    z = np.load(ROOT / "room03_work/masks.npz")
    parts = c.surfaces(z, lab, json.loads((ROOT / "room03_work/floor.json").read_text()))
    f = parts.pop("floor")
    lamp = f * smooth(blur_inside(lab[..., 2], (f > 0.6).astype(np.float32), 4), 20, 28)      # lit orange by the lamp; the rest only gets back what the window light took
    metal = np.max([parts.pop(n) for n in ("pole", "rail", "metal") if n in parts], axis=0)
    screen = np.zeros((c.H, c.W), np.uint8)                   # not the TV picture and the stones of the lamp foot
    cv2.fillPoly(screen, [np.array([(728, 798), (888, 798), (888, 938), (728, 972)], np.int32)], 1)
    metal = metal * (1 - np.maximum(screen, cv2.erode((z["stones"] > 0).astype(np.uint8), np.ones((3, 3)))))
    small = lambda q: cv2.resize(q.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
    sofa = np.maximum.reduce([poly(q, 0.4) for q in SOFA3])      # nothing of wall or floor may reach the sofa; lamp, foot and sofa leg are done at full size
    lamp_at = np.maximum.reduce([poly(q, 0.5) for q in ([(1204, 780), (1238, 780), (1240, 1100), (1320, 1200), (1066, 1200), (1200, 1120)], [(878, 1028), (910, 1028), (910, 1074), (878, 1074)])])
    side = np.maximum.reduce([sofa, poly([(528, 660), (548, 660), (548, 718), (528, 718)], 0.4), poly([(832, 930), (858, 930), (858, 1042), (832, 1042)], 0.4), poly([(1628, 940), (1652, 962), (1652, 1042), (1628, 1042)], 0.4)])
    metal = small(metal) * (1 - lamp_at) * (1 - sofa)
    white = small(np.minimum(np.sum(list(parts.values()), axis=0), 1) * (1 - screen)) * (1 - metal) * (1 - side)
    return [("metal", metal), ("white", white), ("shine", small(f - lamp) * (1 - metal) * (1 - sofa)), ("lamp wood", small(lamp) * (1 - metal) * (1 - sofa)),
            ("cream", cream03(cv2.resize(lab, (W, H), interpolation=cv2.INTER_AREA)))]


def photo05(lab):
    """Photo 05 has finished SAM masks too (room05_work): walls, lamp, cream and brown cloth, leaves, floor."""
    z = np.load(ROOT / "room05_work/masks.npz")
    m = lambda *names: cv2.resize(np.any([z[n] > 0 for n in names], axis=0).astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
    L, a, b = (cv2.GaussianBlur(c, (0, 0), 0.6) for c in cv2.split(lab))
    leaf = m("plant") * smooth(-a, 4, 8) * smooth(b, 0, 5)
    lit = smooth(b, 14, 22) * smooth(L, 48, 58)
    wood = smooth(b, 6, 10) * smooth(a, -1, 2) * (1 - smooth(np.hypot(a, b), 30, 38)) * smooth(L, 55, 62)
    floor = np.maximum(m("floor"), poly([(1002, 815), (1035, 800), (1140, 800), (1140, 850), (1110, 900), (1058, 912), (1008, 880)], 0.5) * wood * (1 - m("redtable", "table", "vase")))
    # sofa, seat and towels end exactly at their own edge
    towels = poly([(739, 757), (750, 748), (800, 743), (846, 756), (850, 771), (853, 779), (840, 784), (782, 798), (764, 788), (744, 780)], 0.5)
    behind = poly([(643, 740), (912, 740), (912, 813), (906, 812), (862, 786.5), (850, 780), (740, 784.5), (643, 796)], 0.5) * (1 - towels)
    front = poly([(532, 818), (643, 797), (740, 785), (852, 780), (862, 787), (906, 813), (906, 862), (610, 905), (580, 878), (440, 893), (440, 868), (532, 860)], 0.5) * (1 - towels) * (1 - smooth(L, 62, 70))
    cream = np.maximum(m("sofa", "white1", "white2", "white3") * (1 - behind) * (1 - front), towels)
    seat = np.maximum(m("seat") * (1 - behind) * (1 - towels), front * m("sofa", "towels", "seat"))
    floor = np.maximum(floor, behind * m("sofa", "towels", "seat"))
    frame = poly([(1347, 614), (1352, 615), (1742, 624), (1737, 640), (1735, 905), (1742, 919), (1690, 917), (1345, 804), (1352, 795), (1353, 626)], 0.5)
    order = [("shade", m("shade") * (1 - lit)), ("metal", m("pole", "legs", "black")), ("leaf", leaf), ("brown", seat), ("cream", cream),
             ("curtain", m("curtain")), ("tv", np.maximum(m("tv"), frame * (1 - m("screen")))), ("white", m("wall", "ceiling")), ("floor", floor)]
    used, out = np.zeros((H, W), np.float32), []
    for kind, q in order:
        q = np.minimum(q, 1 - used)
        used = used + q
        out.append((kind, q.astype(np.float32)))
    return out


def fine5(lab, x0=0, y0=0, k=1.0):
    """Asked for later in photo 05: (neutral share of TV frame and legs, 0, 0, window blue on the white cushions) of a crop."""
    h, w = lab.shape[:2]
    z = np.load(ROOT / "room05_work/masks.npz")
    def part(names, grow):
        q = cv2.resize(np.any([z[n] > 0 for n in names], axis=0).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        q = cv2.dilate(q, np.ones((grow, grow), np.uint8))[y0:y0 + round(h / k), x0:x0 + round(w / k)].astype(np.float32)
        return cv2.resize(cv2.GaussianBlur(q, (0, 0), 0.7), (w, h), interpolation=cv2.INTER_LINEAR)
    def area(q, soft=0.3):
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.round((np.array(q, np.float64) - (x0, y0)) * k * 16).astype(np.int32)], 1, shift=4)
        return cv2.GaussianBlur(m.astype(np.float32), (0, 0), soft * k)
    L, a, b = (cv2.GaussianBlur(c, (0, 0), 0.3 * k) for c in cv2.split(lab))
    frame = area([(1346, 612), (1744, 622), (1740, 640), (1738, 905), (1744, 921), (1690, 920), (1344, 806), (1351, 795), (1351, 626)]) * (1 - area([(1361.3, 621.5), (1711.7, 634.7), (1711.2, 897.6), (1360.4, 788.4)]))
    legs = np.maximum(part(["legs"], 7), area([(1760, 1090), (1800, 1090), (1800, 1108), (1760, 1108)])) * (1 - smooth(b, 2, 7)) * (np.arange(h)[:, None] / k + y0 > 795)
    seam = area([(222, 1040), (232, 1046), (172, 1200), (154, 1200)])                       # shadow between the two cushions
    corner = area([(0, 1003), (55, 964), (112, 930), (170, 934), (170, 1060), (0, 1120)])   # missed by the SAM mask
    cloth = np.maximum(part(["white1", "white2", "white3"], 5), corner) * (1 - part(["blue"], 1) * smooth(np.hypot(a, b), 14, 20)) * smooth(L, 56, 64) * (1 - smooth(np.hypot(a, b), 20, 28))
    cloth = np.maximum(cloth, seam * (1 - smooth(np.hypot(a, b), 20, 28)))
    none = np.zeros((h, w), np.float32)
    return 0.95 * np.maximum(frame, legs).astype(np.float32), none, none, none, none, none, none, none, cloth.astype(np.float32)


def correct05(lab):
    """What the user wants corrected in photo 05: wall, ceiling, shelves, stairs, and the cold window light on the floor. Nothing else."""
    parts = dict(photo05(lab))
    L, a, b = (cv2.GaussianBlur(c, (0, 0), 0.6) for c in cv2.split(lab))
    rail = np.zeros((H, W), np.uint8)
    for q, t in (([(1031, 804), (1031, 648), (1138, 645), (1138, 804)], 6), ([(846, 752), (846, 634), (918, 632)], 6)):
        cv2.polylines(rail, [np.array(q, np.int32)], False, 1, t)
    out = np.maximum.reduce([poly(q, 0.5) for q in ([(256, 598), (315, 598), (315, 690), (256, 690)], [(636, 738), (750, 738), (750, 756), (636, 756)], [(560, 860), (1000, 860), (1000, 960), (560, 960)],
                                                    [(700, 1185), (780, 1185), (780, 1200), (700, 1200)])] + [poly([(0, 640), (88, 640), (100, 890), (0, 945)], 0.5) * (1 - smooth(L, 62, 72)), poly([(822, 592), (856, 592), (856, 632), (822, 632)], 0.5) * (1 - smooth(L, 72, 80)), parts["tv"], cv2.GaussianBlur(rail.astype(np.float32), (0, 0), 0.5)])      # paper lamp, candles, window sill, dark plant pots, steel rail
    white = parts["white"] * smooth(L, 44, 56) * (1 - out)
    f = (parts["floor"] > 0.6).astype(np.float32)
    cold = parts["floor"] * (1 - smooth(blur_inside(b, f, 4), 6, 13))        # clean floor has b 17
    return [("white", white.astype(np.float32)), ("shine", cold.astype(np.float32))]


SOFA3 = [[(838, 842), (850, 827), (1175, 819), (1175, 1023), (856, 1036.5), (849, 1030), (843, 968), (838, 930)], [(1175, 796), (1538, 784), (1560, 770), (1641, 790), (1641, 1035), (1233, 1053), (1186, 1062), (1175, 1050)]]


def cream03(lab):
    """Cream side and front of the sofa, without the leaves and the lamp pole before it."""
    a, b = (cv2.GaussianBlur(lab[..., i], (0, 0), 1) for i in (1, 2))
    green = cv2.dilate(((a < -3) & (b > 5)).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
    pole = poly([(1209, 780), (1232, 780), (1232, 1070), (1209, 1070)], 0.5)
    m = np.maximum(poly([(1175, 796), (1538, 784), (1560, 770), (1640, 790), (1640, 1034), (1233, 1052), (1186, 1061), (1175, 1050)], 0.6), poly([(845, 970), (1175, 959), (1175, 1022), (856, 1036), (850, 1030), (843, 968)], 0.6))
    return (m * (1 - cv2.GaussianBlur(green, (0, 0), 0.6)) * (1 - pole)).astype(np.float32)


# Photo 02, second pass at full size: the edge of every mask follows the pixels themselves
STAND = [[(181, 1137), (183, 1129), (194, 1125), (197, 1118), (207, 1108), (296, 1074), (318, 1060), (336, 1053), (337, 1045), (341, 1042), (341, 617), (343, 616), (343, 458),
          (357.5, 458), (357.5, 616), (360, 617), (360.5, 1036), (364, 1046), (372, 1045), (380, 1041), (436, 1024), (441, 1026), (443, 1030), (452, 1031), (451, 1034), (426, 1053),
          (436, 1066), (437, 1078), (428, 1094), (410, 1109), (388, 1121), (393, 1131), (396, 1145), (407, 1158), (390, 1168), (370, 1143), (380, 1135), (376, 1130), (345, 1143),
          (310, 1152), (285, 1152), (265, 1145), (254, 1132), (254, 1117), (258, 1111), (251, 1115), (247, 1125), (195, 1135)],
         [(274, 350), (318, 352), (318, 386), (274, 386)], [(899, 667), (910, 664), (919, 670), (926, 685), (926, 745), (913, 745), (913, 698), (900, 690)]]
RIM = [([(310, 362), (455, 367), (464, 371), (469, 382), (470, 456), (465, 464), (362, 436), (352, 442), (350, 460)], 17),
       ([(173, 477), (173, 381), (200, 377), (230, 376), (286, 380), (338, 389), (376, 400), (389, 408), (389, 490)], 8)]
STEEL = [(q, w + 7) for q, w in LINES["02"][3:]] + [([(1484, 1026), (1484, 1052)], 16)]
PLANTS = [[(140, 595), (640, 595), (640, 840), (380, 880), (140, 880)], [(620, 590), (965, 590), (965, 792), (620, 792)], [(1188, 690), (1492, 690), (1492, 965), (1188, 965)],
          [(1630, 495), (1800, 495), (1800, 1000), (1630, 1000)]]
POSTER = [(0, 654), (368, 639), (368, 872), (0, 912)]
FRINGE = [[(372, 595), (1008, 595), (1008, 752), (640, 762), (530, 832), (372, 855)], [(140, 595), (372, 595), (372, 639), (140, 649)]]


def fine(lab, x0=0.0, y0=0.0, k=1.0):
    """(neutral share, leaf mask, floor rim at the lamp foot) of a crop of photo 02 that starts at x0, y0 (1800 px coordinates), scale k."""
    h, w = lab.shape[:2]
    pts = lambda q: np.round((np.array(q, np.float64) - (x0, y0)) * k * 16).astype(np.int32)
    def area(polys):
        m = np.zeros((h, w), np.uint8)
        for q in polys:
            cv2.fillPoly(m, [pts(q)], 1, shift=4)
        return cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.35 * k)
    def line(jobs):
        m = np.zeros((h, w), np.uint8)
        for q, t in jobs:
            cv2.polylines(m, [pts(q)], False, 1, max(round(t * k), 1), shift=4)
        return cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.35 * k)
    L, a, b = (cv2.GaussianBlur(c, (0, 0), 0.3 * k) for c in cv2.split(lab))
    leaf = area(PLANTS) * smooth(-a, 5, 10) * smooth(np.hypot(a, b), 9, 15) * (1 - smooth(L, 86, 92))
    lit = smooth(b, 14, 22) * smooth(L, 44, 54)                     # lit inside of the shade
    stand = np.maximum(area(STAND) * (1 - smooth(-a, 9, 13) * smooth(b, 2, 8)), line(RIM) * (1 - lit))
    cold = smooth(-b, 0, 2.5) * np.maximum(area(FRINGE) * (1 - area([POSTER])), line(STEEL))
    glow = area([[(612, 640), (690, 640), (690, 765), (612, 765)]]) * smooth(L, 74, 80) * (1 - smooth(np.hypot(a, b), 16, 24)) * smooth(b, 0.5, 2)   # green rim on the wall
    grey = np.maximum(np.maximum(0.93 * stand, 0.9 * cold * (1 - leaf)), 0.9 * glow)
    rim = np.zeros((h, w), np.uint8)
    cv2.fillPoly(rim, [pts(STAND[0])], 1, shift=4)
    cv2.polylines(rim, [pts(STAND[0])], True, 1, max(round(16 * k), 1), shift=4)
    rim[:max(min(round((1015 - y0) * k), h), 0)] = 0
    rim = cv2.GaussianBlur(rim.astype(np.float32), (0, 0), 1.5 * k)
    return grey, leaf * (1 - np.maximum(stand, glow)), rim * (1 - stand)


# Photo 03: black lamp with its foot, sofa leg, white TV frame
STAND3 = [[(1385, 334), (1400, 317), (1430, 299), (1470, 283), (1520, 269), (1560, 262), (1600, 259), (1640, 258), (1670, 259), (1690, 265), (1706, 275), (1706, 405), (1709, 412), (1703, 422),
           (1672, 435), (1621, 447), (1560, 455.5), (1500, 459), (1440, 460.5), (1400, 458), (1384, 451)],
          [(1509, 245), (1524, 243), (1554, 145), (1565, 129), (1582, 129), (1591, 160), (1592, 290), (1560, 290), (1556, 190), (1545, 272), (1513, 272)],
          [(1214, 440), (1231, 440), (1231, 622), (1231, 1090), (1232, 1110), (1240, 1112), (1238, 1135), (1250, 1141.5), (1270, 1152), (1290, 1168), (1304, 1186), (1313, 1201), (1072, 1201), (1074, 1195),
           (1081, 1190), (1126, 1175), (1129, 1160), (1136, 1152), (1143, 1145), (1155, 1134.5), (1170, 1128.5), (1190, 1126.5), (1210, 1129), (1210, 623), (1214, 622)],
          [(884, 1034), (903.5, 1032), (903.5, 1062), (899, 1067), (889, 1067), (884, 1062)]]
FRAME3 = ([(541, 606), (687, 606), (688, 721), (565, 754), (541, 754)], [(557, 613.5), (680, 612.5), (680, 713), (557, 743)])
LIT3 = [(1386, 449), (1400, 440), (1430, 430), (1480, 417), (1530, 410), (1580, 405), (1630, 403.5), (1670, 405), (1695, 408), (1705, 413), (1690, 424), (1600, 447), (1500, 458), (1420, 458.5), (1400, 457), (1386, 453)]
BROWN3 = [(839, 910), (846, 916), (1000, 911), (1175, 906), (1175, 959), (849, 971), (842, 955)]


def fine3(lab, x0=0.0, y0=0.0, k=1.0):
    """(neutral share, leaf mask, wood rim, striped brown cloth, orange spot on a leaf) of a crop of photo 03."""
    h, w = lab.shape[:2]
    def area(polys, soft=0.35):
        m = np.zeros((h, w), np.uint8)
        for q in polys:
            cv2.fillPoly(m, [np.round((np.array(q, np.float64) - (x0, y0)) * k * 16).astype(np.int32)], 1, shift=4)
        return cv2.GaussianBlur(m.astype(np.float32), (0, 0), soft * k)
    def line(jobs, soft=0.35):
        m = np.zeros((h, w), np.uint8)
        for q, t in jobs:
            cv2.polylines(m, [np.round((np.array(q, np.float64) - (x0, y0)) * k * 16).astype(np.int32)], False, 1, max(round(t * k), 1), shift=4)
        return cv2.GaussianBlur(m.astype(np.float32), (0, 0), soft * k)
    L, a, b = (cv2.GaussianBlur(c, (0, 0), 0.3 * k) for c in cv2.split(lab))
    c = np.hypot(a, b)
    lit = area([LIT3]) * smooth(L, 48, 60)
    stand = np.maximum(area(STAND3), line([([(1223, 445), (1224, 405), (1236, 391), (1260, 386), (1370, 368), (1400, 365), (1480, 352), (1545, 337), (1565, 325), (1574, 305)], 15), ([(1231, 1091), (1248, 1118), (1262, 1133), (1269, 1150)], 2)]))
    stand = stand * (1 - lit) * (1 - smooth(-a, 9, 13) * smooth(b, 4, 10))
    stand = np.maximum(stand, area([FRAME3[0]]) * (1 - area([FRAME3[1]])))
    spot = area([[(1652, 838), (1705, 834), (1704, 864), (1655, 864)]], 2) * smooth(b, 18, 28) * smooth(a, -22, -8)
    leaf = area([[(1205, 470), (1800, 470), (1800, 1112), (1740, 1100), (1600, 960), (1320, 985), (1320, 800), (1205, 700)]]) * smooth(-a, 5, 10) * smooth(c, 9, 15) * (1 - smooth(L, 88, 94))
    pale = area([[(1240, 100), (1800, 100), (1800, 980), (1650, 960), (1640, 780), (1480, 760), (1250, 700)]]) + area([[(862, 868), (1002, 868), (1002, 904), (862, 904)]]) * (1 - smooth(c, 9, 14))
    cold = smooth(-b, 0, 2.5) * np.minimum(pale, 1)
    grey = np.maximum(0.93 * stand, 0.9 * cold * (1 - leaf))
    wall = area([[(1232, 440), (1300, 440), (1300, 690), (1232, 690)]]) * (1 - area([[(1228, 596), (1237, 596), (1237, 642), (1228, 642)]])) * smooth(L, 50, 60) * (1 - smooth(-a, 3, 7))      # glow of the table lamp
    glow = area([[(1490, 600), (1610, 600), (1610, 705), (1490, 705)]]) * smooth(L, 72, 78) * (1 - smooth(c, 16, 24))                         # green rim around the leaves
    shelf = (area([[(234, 390), (533, 400), (533, 830), (234, 840)]]) * (1 - area([[(433, 600), (487, 600), (487, 660), (433, 660)]])) + area([[(528, 708), (549, 708), (549, 724), (528, 724)]])) * smooth(-b, 0, 2.5)
    grey = np.maximum.reduce([grey, 0.9 * wall, 0.9 * glow, 0.9 * shelf])
    rim = line([(STAND3[2][12:] + STAND3[2][7:12], 16), (STAND3[3], 10), ([(1232, 1052), (1232, 1112)], 12), ([(850, 1037), (1175, 1024), (1185, 1062), (1233, 1054), (1640, 1036)], 14)], 1.0) * smooth(a, 2, 6) * smooth(b, 8, 14)
    brown = area([BROWN3]) * (1 - smooth(L, 62, 70)) * (1 - stand)
    cream = area(SOFA3) * smooth(L, 58, 66) * (1 - smooth(-a, 1, 5) * smooth(b, 4, 8)) * (1 - stand) * np.maximum(area([SOFA3[1]]), area([[(843, 966), (1175, 957), (1175, 1024), (850, 1037)]]))
    cream = np.maximum(cream, area([[(1478, 738), (1560, 762), (1572, 770), (1538, 785), (1458, 788)]]) * smooth(L, 58, 66) * (1 - smooth(-a, 1, 5)))
    pale = area([[(1151, 690), (1156, 674), (1166, 672), (1212, 686), (1212, 700), (1190, 718), (1148, 758), (1109, 732), (1090, 730.5), (1068, 727), (1064, 722), (1064, 711), (1092, 712), (1118, 700), (1137, 689)],
                 [(1231, 690), (1310, 706), (1296, 722), (1288, 722), (1250, 790), (1231, 790)], [(1036, 752), (1130, 822), (1090, 822), (1040, 775)]]) * smooth(L, 60, 68) * (1 - smooth(c, 20, 28)) * (1 - stand)
    top = area([[(838, 850), (850, 827), (1175, 819), (1175, 908), (846, 917), (838, 905)]]) * (1 - area([[(862, 826), (880, 806), (960, 804), (1006, 852), (1004, 904), (880, 904)]])) * (1 - brown)
    edge = area([[(833, 925), (840, 925), (846, 968), (853, 1032), (846, 1034), (838, 975)]], 0.8) * smooth(L, 58, 66)
    return grey, leaf * (1 - stand), rim * (1 - stand), brown, spot, cream, top, edge, pale


def overlay(name, small, parts):
    vis = cv2.cvtColor(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR).astype(np.float32) * 0.9
    for kind, m in parts:
        colour = dict(floor=(90, 190, 0), shine=(90, 190, 0), mint=(200, 60, 170), niche=(0, 170, 255), metal=(0, 200, 255), shade=(60, 60, 255), curtain=(200, 60, 170), leaf=(60, 230, 170), tv=(200, 200, 60), brown=(40, 70, 150)).get({"mint wall": "mint", "cold floor": "floor"}.get(kind, kind), (0, 130, 255) if kind in ("lamp wood", "stone foot", "cream") else (255, 110, 0))
        vis = vis * (1 - 0.5 * m[..., None]) + 0.5 * m[..., None] * np.array(colour, np.float32)
    if name in ("02", "03"):
        for m, colour in zip((fine if name == "02" else fine3)(cv2.cvtColor(small.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)), ((0, 220, 255), (0, 200, 0))):
            vis = vis * (1 - 0.5 * m[..., None]) + 0.5 * m[..., None] * np.array(colour, np.float32)
    cv2.imwrite(str(ROOT / "masks" / f"{name}_mask.jpg"), vis.clip(0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 93])


if __name__ == "__main__":
    small = cv2.resize(cv2.imread(str(ROOT / f"{sys.argv[1]}_true.jpg")), (W, H), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    overlay(sys.argv[1], small, photo05(lab) if sys.argv[1] == "05" else masks(sys.argv[1], lab))
    if sys.argv[1] == "05":                               # white: colour will change, black: stays as in the photo
        cv2.imwrite(str(ROOT / "masks" / "05_correction_bw.jpg"), (np.maximum.reduce([np.sum([m for _, m in masks("05", lab)], axis=0), fine5(lab)[0], fine5(lab)[-1]]).clip(0, 1) * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])
