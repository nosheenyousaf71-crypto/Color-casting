"""Photo 05: HQ-SAM (tiny) masks from hand-placed boxes; ceiling, window and floor edge are polygons. Everything left over is white wall, shelf or stairs.

    python room05_edges.py <work folder>
"""
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from segment_anything_hq import SamPredictor, sam_model_registry
from room02_edges import free

W, H = 2352, 1568
# object: [(box, points on it, points beside it)]
ASK = dict(
    blue=[((296, 1108, 690, 1418), [(480, 1220), (560, 1300), (360, 1200)], [(300, 1400), (650, 1400)])],
    yellow=[((573, 950, 697, 1124), [(640, 1040), (610, 980)], [(560, 1050)])],
    fur=[((488, 935, 657, 1138), [(550, 1030), (600, 1100)], [(650, 1020)])],
    pinkish=[((396, 914, 512, 1070), [(450, 980), (480, 1030)], [(560, 1000)])],
    towels=[((964, 974, 1118, 1056), [(1040, 1000), (1060, 1040)], [(950, 1060)])],
    white1=[((0, 1210, 298, 1568), [(120, 1350), (100, 1480), (240, 1300)], [(330, 1300), (150, 1210), (330, 1500)])],
    white2=[((212, 1268, 586, 1568), [(400, 1420), (330, 1500), (520, 1500)], [(560, 1350), (650, 1500), (200, 1400)])],
    white3=[((406, 1050, 582, 1200), [(480, 1090), (560, 1140)], [(560, 1050), (380, 1080)])],
    seat=[((548, 1020, 1190, 1568), [(750, 1250), (700, 1500), (900, 1080), (1080, 1090), (800, 1400)], [(900, 1200), (1040, 1010), (900, 1300)])],
    sofa=[((0, 940, 1186, 1568), [(250, 1130), (60, 1240), (780, 1000), (950, 1190), (330, 1050), (710, 1040)], [(200, 950), (1000, 1300), (900, 960)])],
    redtable=[((1098, 1072, 1318, 1412), [(1210, 1110), (1107, 1250), (1174, 1180)], [(1140, 1250), (1210, 1180)])],
    table=[((1138, 1190, 1572, 1568), [(1350, 1300), (1300, 1400), (1430, 1500), (1180, 1450), (1515, 1430)], [(1300, 1500), (1412, 1230)])],
    vase=[((1382, 1172, 1444, 1282), [(1412, 1240), (1412, 1200)], [])],
    shade=[((546, 602, 722, 700), [(630, 640), (690, 660)], [])],
    flowers=[((1306, 1026, 1496, 1180), [(1410, 1150), (1335, 1075), (1448, 1097), (1480, 1078)], [(1360, 1150), (1480, 1150)])],
    tv=[((1760, 800, 2278, 1202), [(2000, 1000), (1770, 950), (2250, 1000)], [])],
    legs=[((1726, 1046, 1876, 1248), [(1760, 1150), (1850, 1150)], [(1805, 1180)]), ((2078, 1176, 2312, 1474), [(2125, 1300), (2260, 1330)], [(2190, 1350)])],
    curtain=[((366, 610, 490, 965), [(430, 700), (400, 750)], [(520, 700)]), ((994, 650, 1062, 975), [(1030, 750)], [(970, 700)])],
    cabinet=[((1070, 818, 1130, 972), [(1100, 890)], []), ((1130, 786, 1200, 974), [(1190, 900), (1150, 940)], [])],
    bench=[((722, 910, 972, 996), [(780, 932), (900, 940)], [(880, 980)])],
    pot=[((1008, 932, 1052, 978), [(1030, 955)], []), ((908, 880, 946, 920), [(927, 902)], [])],
    statue=[((1566, 632, 1676, 740), [(1640, 680), (1600, 730)], []), ((1742, 548, 1800, 592), [(1770, 572)], []), ((1910, 626, 2010, 716), [(1950, 685), (1975, 680)], []),
            ((2158, 440, 2216, 490), [(2185, 470)], []), ((1586, 818, 1708, 856), [(1640, 838)], []), ((2278, 626, 2302, 694), [(2290, 660)], []),
            ((1688, 936, 1768, 1002), [(1740, 965), (1720, 990)], []), ((1592, 604, 1654, 620), [(1625, 611)], []), ((1790, 670, 1818, 728), [(1803, 714)], [])],
)
WINDOW = [[415, 606], [1060, 652], [1060, 975], [840, 975], [840, 945], [410, 945]]
CEILING = [[0, 0], [2352, 0], [2352, 262], [1545, 506], [1345, 490], [1115, 584], [1060, 648], [370, 606], [340, 498], [248, 398], [85, 376], [0, 306]]
SCREEN = [[1781, 813], [1887, 817], [2237, 831], [2236, 1174], [1778, 1031]]
SOFA = [[0, 1238], [250, 1049], [262, 1040], [355, 974], [400, 956], [575, 945], [832, 944], [832, 1044], [970, 1026], [1115, 1040], [1184, 1062], [1184, 1168], [812, 1244], [962, 1568], [0, 1568]]   # everything in it that nothing else claims
POLE = [([(635, 580), (635, 606)], 7), ([(636, 580), (706, 599), (716, 612), (717, 660), (719, 679), (728, 683), (821, 680), (830, 688), (831, 700)], 6), ([(831, 698), (832.5, 800)], 7), ([(832.5, 800), (833, 1042)], 9)]
SEAT_EDGE = [[[700, 1160], [770, 1150], [815, 1245], [966, 1568], [880, 1568]], [[1080, 1046], [1184, 1062], [1184, 1126], [1080, 1134]]]
PANEL = [[784, 1191], [1100, 1131], [1184, 1128], [1184, 1170], [812, 1246]]
OWN = [([[1838, 582], [2043, 547], [2043, 714], [1838, 724]], [[1910, 599], [2036, 581], [2036, 708], [1910, 715]]),       # taupe shelf boxes without their white back
       ([[1551, 745], [1829, 731], [1829, 804], [1820, 804], [1820, 737], [1620, 750], [1618, 822], [1583, 824], [1590, 848], [1553, 850]], None)]
FLOOR = [[812, 1245], [960, 1568], [2352, 1568], [2352, 1340], [2050, 1248], [1549, 1090], [1549, 1060], [1494, 1045], [1478, 1042], [1352, 1060], [1342, 1067], [1304, 1068], [1303, 1051], [1221, 1019], [1190, 1022], [1190, 975], [1060, 965], [838, 985], [838, 1045], [960, 1030], [1185, 1060], [1185, 1170]]


def area(*polys):
    m = np.zeros((H, W), np.uint8)
    for q in polys:
        cv2.fillPoly(m, [np.array(q, np.int32)], 1)
    return m > 0


def main():
    work = Path(sys.argv[1])
    rgb = cv2.cvtColor(cv2.resize(cv2.imread(str(Path(__file__).parent / "05_true.jpg")), (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    m = {}
    free()
    sam = SamPredictor(sam_model_registry["vit_tiny"](checkpoint=hf_hub_download("lkeab/hq-sam", "sam_hq_vit_tiny.pth", local_files_only=True)).cuda().eval())
    with torch.inference_mode(), torch.autocast("cuda", torch.float16):
        sam.set_image(rgb)
        for g, jobs in ASK.items():
            m[g] = np.zeros((H, W), bool)
            for box, pos, neg in jobs:
                r, s, _ = sam.predict(point_coords=np.array(pos + neg, np.float32), point_labels=np.array([1] * len(pos) + [0] * len(neg)),
                                      box=np.array(box, np.float32), multimask_output=False, hq_token_only=False)
                print(f"{g:9s} score {float(s[0]):.2f} fills {r[0][box[1]:box[3], box[0]:box[2]].mean():.2f} of box")
                keep = np.zeros((H, W), bool); keep[box[1]:box[3], box[0]:box[2]] = True
                m[g] |= r[0].astype(bool) & keep
    del sam; free()
    lab = cv2.cvtColor(cv2.GaussianBlur(rgb, (0, 0), 0.8).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    green = (a < -6) & (b > 3)
    zone = area([[0, 380], [330, 740], [330, 1010], [200, 1080], [130, 1200], [0, 1240]], [[275, 785], [820, 785], [820, 960], [500, 960], [330, 960]],
                [[945, 845], [1105, 845], [1105, 975], [945, 975]], [[1125, 740], [1200, 740], [1200, 975], [1125, 975]], [[1300, 1025], [1500, 1025], [1500, 1200], [1300, 1200]])
    red = area([[330, 800], [620, 800], [620, 950], [330, 950]]) & (a > 8)
    olive = area([[275, 785], [820, 785], [820, 945], [330, 960]]) & (b > 12) & (a < 4) & (L < 78)
    m["screen"] = area(SCREEN)
    pole = np.zeros((H, W), np.uint8)
    for q, t in POLE:
        cv2.polylines(pole, [np.round(np.array(q) * 16).astype(np.int32)], False, 1, t, shift=4)
    m["pole"] = pole > 0
    m["own"] = np.any([area(q) & ~(area(h) if h else False) for q, h in OWN], axis=0)
    m["cabinet"] &= b > 12
    furniture = np.any([m[n] for n in ("sofa", "seat", "white1", "white2", "white3", "pinkish", "fur", "yellow", "blue", "shade", "pole")], axis=0)
    m["plant"] = (zone & (green | red) | olive | m.pop("flowers")) & ~furniture
    m["window"] = area(WINDOW)
    m["floor"] = area(FLOOR)
    m["sofa"] |= area(SOFA)
    m["seat"] = (m["seat"] | (area(*SEAT_EDGE) & area(SOFA))) & ~area(PANEL)
    m["black"] = (m["statue"] & area([[1580, 815], [1712, 815], [1712, 858], [1580, 858]], [[2274, 620], [2306, 620], [2306, 697], [2274, 697]], [[1684, 980], [1770, 980], [1770, 1004], [1684, 1004]])
                  | area([[2300, 1420], [2352, 1420], [2352, 1450], [2300, 1450]]) & (b < 0) & (L < 66))
    order = ["pole", "black", "plant", "vase", "redtable", "table", "towels", "yellow", "blue", "fur", "pinkish", "white2", "white1", "white3", "seat", "sofa", "shade", "screen", "tv", "legs",
             "pot", "bench", "cabinet", "statue", "own", "curtain", "window", "floor"]      # the first one that claims a pixel keeps it
    taken = np.zeros((H, W), bool)
    for n in order:
        m[n] &= ~taken
        taken |= m[n]
    m["ceiling"] = area(CEILING) & ~taken
    m["wall"] = ~(taken | m["ceiling"])
    np.savez(work / "masks.npz", **m)
    over = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) * 0.45
    for (g, q), v in zip(m.items(), np.random.default_rng(5).integers(0, 255, (len(m), 3))):
        over[q] += 0.55 * v
    cv2.imwrite(str(work / "masks.jpg"), over.astype(np.uint8))


if __name__ == "__main__":
    main()
