"""Photo 08: category masks (SegFormer + HQ-SAM + measured straight edges) and the correction mask. No colour is changed.

Needs room08_work/seg.npz (room02_seg_depth.py) and sam.npz (room08_sam.py). Writes room08_work/categories.npz (3600 x 2400),
masks/08_categories.jpg, masks/08_correction_bw.jpg.
"""
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
W, H, Z = 3600, 2400, 2
STRUCTURE = {   # straight edges, 1800 px coordinates
    "ceiling": [[(0, 0), (330, 0), (700, 350), (575, 362), (400, 265), (0, 281)]],
    "wall": [[(0, 281), (400, 265), (575, 362), (700, 345), (640, 215), (470, 0), (1150, 0), (1160, 800), (1090, 862), (950, 862), (950, 838), (840, 838), (560, 845), (240, 845), (0, 915)]],
    "white door / frame": [[(-5, 367), (50, 366.5), (50, 910), (-5, 920)], [(148, 362.5), (380.5, 356.5), (380.5, 845), (148, 880)]],
    "floor": [[(690, 850), (740, 838), (952, 838), (952, 862), (1190, 895), (1203, 874), (1308.5, 989), (1308.5, 1015), (1335, 1015), (1335, 1046), (1360, 1048), (1474, 1200), (400, 1200), (520, 1090)], [(-5, 908), (45, 895), (45, 906), (-5, 915)]],
    "window frame": [[(1197, 0), (1309, 0), (1358.5, 0), (1641.5, 0), (1642, 1200), (1474, 1200), (1358.5, 1047), (1335, 1046), (1334, 1015), (1309, 1015), (1201, 878)]],
    "window view": [[(1201, 0), (1253.5, 0), (1253.5, 181), (1201, 260)], [(1256.5, 0), (1309, 0), (1309, 107), (1256.5, 179)], [(1204, 294), (1253.5, 236), (1253.5, 893), (1206, 846)], [(1256.5, 233), (1309, 173.5), (1309, 950), (1256.5, 896)],
                    [(1438, 0), (1516.6, 0), (1516.6, 1146), (1386.6, 1013), (1386.6, 64)], [(1641.5, 0), (1805, 0), (1805, 1205), (1642, 1205)]],
    "table": [[(0, 911), (122, 873), (240, 838.5), (650, 841), (519, 905), (511, 1109), (420, 1200), (0, 1200)], [(688, 1110), (696, 1060), (708, 1200), (694, 1200)]],
    "painting": [[(789, 246), (943, 240.5), (944, 474), (789, 475)]],
    "sofa / lamp": [[(424, 803), (440, 795), (490, 788), (548, 786), (552, 798), (530, 820), (480, 832), (432, 829)]],
    "steel": [[(315, 0), (470, 0), (640, 213), (735, 320), (735, 350), (716, 350), (600, 262)], [(552, 0), (568, 0), (570, 116), (554, 98)], [(660, 0), (673, 4), (674, 244), (663, 230)], [(668, 0), (675, 0), (731, 112), (723, 118)], [(720, 113), (730, 113), (730, 322), (720, 308)]],
}
SAM = {"steel": ["beam"], "plant": ["hanging plant", "upper plant", "trailing plant"], "painting": ["painting"], "curtain": ["curtain"], "stove": ["stove", "stove glass", "pipe"], "sofa / lamp": ["sofa", "pillow", "orange seat", "side table", "lamp shade", "lamp foot"],
       "table": ["table"], "candle holder": ["candle"], "chair": ["leather chair", "small chair", "red chair"]}
SMALL = [[(0, 644), (36, 644), (36, 676), (0, 676)], [(162, 641), (197, 641), (197, 660), (162, 660)], [(841, 824), (889, 824), (889, 841), (841, 841)]]      # door handles, power strip
THIN = [([(888, 826), (905, 823), (930, 831), (952, 836)], 5), ([(454, 806), (454, 712), (457, 701), (465, 695), (490, 692)], 6)]                              # cable, lamp stand
COLOR = {"ceiling": (255, 200, 90), "wall": (235, 120, 60), "white door / frame": (230, 230, 60), "floor": (120, 120, 120), "window frame": (30, 70, 140), "window view": (200, 60, 200), "steel": (170, 170, 220),
         "plant": (40, 200, 40), "painting": (60, 220, 255), "curtain": (160, 60, 110), "stove": (90, 160, 90), "sofa / lamp": (180, 60, 20), "table": (180, 230, 150), "candle holder": (150, 80, 255), "chair": (30, 30, 230)}
URDU = {"ceiling": "Chhat", "wall": "Deewar", "white door / frame": "Safed darwaze / frame", "floor": "Farsh", "window frame": "Khirki / lakri darwaza frame", "window view": "Bahar ka view", "steel": "Steel beam / railing",
        "plant": "Paudhe", "painting": "Painting", "curtain": "Parde", "stove": "Stove / pipe", "sofa / lamp": "Sofa / lamp", "table": "Table", "candle holder": "Candle holder", "chair": "Kursiyan"}
FRAMES = [[(1309, -5), (1358.5, -5), (1358.5, 1045), (1335, 1045), (1334, 1014.5), (1309, 1014.5)], [(1203.6, 849.5), (1308.6, 956), (1308.6, 986), (1204, 864)],
          [(1621.5, -5), (1636, -5), (1637.5, 1205), (1624.5, 1205)]]      # grey metal with blue light on it: steel post, window sill, seal strip
CORRECT = ("ceiling", "wall", "white door / frame")


def polygon(pts):
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.round(np.array(pts) * Z * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    return m


def clean(m, spot, hole):
    """Drop loose spots and fill holes smaller than the given areas (px at 3600)."""
    m = (m > 127).astype(np.uint8)
    for value, limit in ((1, spot), (0, hole)):
        n, lab, stat, _ = cv2.connectedComponentsWithStats((m == value).astype(np.uint8), connectivity=4)
        small = np.flatnonzero(stat[:, cv2.CC_STAT_AREA] < limit)
        m[np.isin(lab, small[small > 0])] = 1 - value
    return m


def guided(guide, m, r=6, eps=4e-4):
    """Guided filter (He et al.) on the lightness."""
    box = lambda x: cv2.blur(x, (2 * r + 1, 2 * r + 1))
    mg, mm = box(guide), box(m)
    a = (box(guide * m) - mg * mm) / (box(guide * guide) - mg * mg + eps)
    b = mm - a * mg
    return np.clip(box(a) * guide + box(b), 0, 1)


def main():
    img = cv2.imread(str(HERE / "08_true.jpg"))
    v = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(v.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    sam = np.load(HERE / "room08_work/sam.npz")
    names = list(COLOR)
    index = np.full((H, W), 255, np.uint8)
    for name in names:                                        # later categories lie in front of earlier ones
        parts = [polygon(q) for q in STRUCTURE.get(name, [])]
        for t in SAM.get(name, []):
            m = clean(sam[t], 400 if "plant" in t else 3000, 60 if "plant" in t else 4000)
            if t == "candle":                                 # only the holder itself, not switch and handle behind it
                n, l, st, _ = cv2.connectedComponentsWithStats(m)
                m = (l == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
                m[:, 440:] = 0; m[:1540, :244] = 0; m[:1540, 314:] = 0
            parts.append(m * 255)
        index[np.max(parts, axis=0) > 127] = names.index(name)
    top = cv2.resize(np.load(HERE / "room08_work/seg.npz")["top"], (W, H), interpolation=cv2.INTER_NEAREST)
    ade = {"ceiling": [5], "wall": [0], "white door / frame": [14, 8], "floor": [3], "window view": [14, 8, 63], "window frame": [14, 8, 63], "plant": [17], "painting": [22], "table": [15], "chair": [19, 30], "curtain": [18, 63, 14]}
    print("SegFormer agrees (share of the category):", {n: round(float(np.isin(top[index == names.index(n)], i).mean()), 2) for n, i in ade.items()})
    print("not assigned: %.3f%%" % (100 * (index == 255).mean()))

    # colour of table and chairs next to things known to be white
    def show(text, m):
        m = cv2.erode(m.astype(np.uint8), np.ones((9, 9))) > 0
        print(f"  {text:28s} L %5.1f  a %5.1f  b %5.1f" % tuple(np.median(lab[m], 0)))
    X, Y = np.meshgrid(np.arange(W) / Z, np.arange(H) / Z)
    is_ = lambda n: index == names.index(n)
    print("LAB in 08_true.jpg (median):")
    show("wall, back", is_("wall") & (X > 580)); show("wall beside the table", is_("wall") & (X > 400) & (X < 570) & (Y > 560)); show("stove, white tiles", is_("stove") & (lab[..., 0] > 60))
    disc = polygon([(310, 865), (510, 865), (510, 935), (310, 935)]) + polygon([(0, 1100), (135, 1100), (135, 1190), (0, 1190)])
    show("table, back", is_("table") & (Y < 930) & (disc == 0)); show("table, front", is_("table") & (Y > 980) & (lab[..., 0] > 60) & (disc == 0))
    show("brown chair", (sam["leather chair"] > 127)); show("red chair", (sam["red chair"] > 127) & (lab[..., 1] > 15))

    # correction mask
    m = np.isin(index, [names.index(n) for n in CORRECT]).astype(np.uint8)
    for q in FRAMES:
        m |= ((polygon(q) > 127) & is_("window frame")).astype(np.uint8)
    own = np.zeros((H, W), np.uint8)
    for q in SMALL:
        own |= polygon(q)
    for q, t in THIN:
        cv2.polylines(own, [np.array(q, np.int32) * Z], False, 255, t * Z, cv2.LINE_AA)
    m[own > 127] = 0
    raw = m.copy()
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    m = clean(m * 255, 1500, 250)
    soft = guided(lab[..., 0] / 100, m.astype(np.float32))
    near = cv2.dilate(m, np.ones((7, 7))) - cv2.erode(m, np.ones((7, 7)))       # soft only at the edge, 3 px on both sides
    soft = np.where(near > 0, soft, m).astype(np.float32)
    soft[np.isin(index, [names.index(n) for n in ("window view", "painting", "candle holder")])] = 0
    soft[is_("plant")] = 0
    count = lambda q: cv2.connectedComponents((q > 0).astype(np.uint8))[0] - 1
    print("pieces before / after cleaning:", count(raw), count(m), " share of photo %.1f%%" % (100 * soft.mean()))
    print("mask inside view, painting, plant, candle holder, table, chair:", {n: round(float(soft[is_(n)].max()), 2) if n in ("window view", "painting", "plant", "candle holder") else round(float(soft[is_(n)].mean()), 4) for n in ("window view", "painting", "plant", "candle holder", "table", "chair")})
    np.savez_compressed(HERE / "room08_work/categories.npz", index=index, names=np.array(names), correction=(soft * 255).astype(np.uint8))
    cv2.imwrite(str(HERE / "masks/08_correction_bw.jpg"), cv2.resize((soft * 255).astype(np.uint8), (1800, 1200), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 96])

    # overlay with legend
    paint = np.zeros((H, W, 3), np.float32)
    for i, n in enumerate(names):
        paint[index == i] = COLOR[n]
    grey = cv2.cvtColor(cv2.cvtColor(v, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR).astype(np.float32)
    o = grey * 0.45 + paint * 0.55
    line = cv2.morphologyEx(index, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    o[line] = 255
    o = cv2.resize(o.astype(np.uint8), (1800, 1200), interpolation=cv2.INTER_AREA)
    legend = np.full((170, 1800, 3), 255, np.uint8)
    for i, n in enumerate(names):
        x, y = 20 + (i % 5) * 356, 18 + (i // 5) * 50
        cv2.rectangle(legend, (x, y), (x + 34, y + 30), tuple(int(c * 0.75 + 40) for c in COLOR[n]), -1); cv2.rectangle(legend, (x, y), (x + 34, y + 30), (60, 60, 60), 1)
        cv2.putText(legend, URDU[n], (x + 44, y + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.imwrite(str(HERE / "masks/08_categories.jpg"), np.vstack([o, legend]), [cv2.IMWRITE_JPEG_QUALITY, 94])


if __name__ == "__main__":
    main()
