"""Correct NN_true.jpg only inside the masks of living_mask.py: LAB a/b only, L stays, nothing is blurred.

    python living_final.py 07    # writes 07_final.jpg, 07_overlay.jpg, 07_compare.jpg in the main folder

The smooth part of a/b is subtracted, so the grain keeps its own variation. White goes to 0/0, the average of
wall and ceiling in the finished living room. Pixels outside the masks are copied from the input.
"""
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from living_fix import H, W, poly, smooth
from living_mask import KEEP, ROOT, STAND3, fine, fine3, fine5, masks, outline, overlay, photo05, stools
from living_spill import blur_inside

FLOOR = {"07": (0.5, 1.5), "08": (1.1, 3.4), "09": (0.3, 0.5)}     # dark floor: colour of its clean part, away from window and lamp


TILES = {"05": ((1310, 600, 1800, 860), (1310, 860, 1800, 1140), (0, 780, 470, 1200)),
         "02": ((130, 340, 640, 1180), (640, 585, 1010, 800), (1010, 690, 1495, 1060), (1625, 490, 1800, 1005)),
         "03": ((225, 385, 540, 845), (540, 600, 690, 775), (830, 640, 1205, 1075), (1205, 120, 1800, 480), (1205, 480, 1800, 840), (1205, 840, 1800, 1200), (1060, 1075, 1205, 1200))}


def second_pass(name, res, to_lab, rng):
    """Photo 02 and 03: black stand and stones neutral, blue rims gone, leaves without blue light and less neon. L stays."""
    k = res.shape[1] / W
    seen = np.zeros(res.shape[:2], bool)
    for x0, y0, x1, y1 in TILES[name]:
        s = np.s_[round(y0 * k):round(y1 * k), round(x0 * k):round(x1 * k)]
        lab = to_lab(res[s])
        grey, leaf, rim, *more = {"02": fine, "03": fine3, "05": fine5}[name](lab, x0, y0, k)
        L0 = lab[..., 0].copy()
        a, b = lab[..., 1], lab[..., 2]
        if more:                                                                           # 03: camera stripes in the brown cloth, lamp spot on a leaf
            brown, spot, cream, top, edge, pale = more
            soft = cv2.GaussianBlur(b, (0, 0), 2)
            a, b = a + 0.9 * pale * np.maximum(1 - a, 0), b + 0.9 * pale * np.maximum(5 - soft, 0)      # window blue on the cream cushions
            a, b = a - 0.9 * cream * np.maximum(a - 4, 0), b - 0.9 * cream * np.maximum(b - 13, 0)
            a, b = a + cream * np.maximum(1 - a, 0) + edge * np.maximum(4 - a, 0), b + cream * np.maximum(6 - b, 0) + edge * np.maximum(10 - b, 0)
            a, b = a - 0.85 * top * np.maximum(a - 9, 0), b - 0.85 * top * np.maximum(b - 13, 0)      # orange rims between the leaves
            a, b = a + 0.85 * brown * (8.5 - a) + 0.85 * spot * (-15 - a), b + 0.85 * brown * (12 - b) + 0.6 * spot * np.minimum(32 - b, 0)
        b = b + leaf * 0.8 * np.maximum(0.75 * np.abs(a) + 1 - b, 0)                       # blue light on veins and shiny leaves
        c = np.hypot(cv2.GaussianBlur(a, (0, 0), 1), cv2.GaussianBlur(b, (0, 0), 1))
        keep = (1 - leaf * np.clip(0.35 * (1 - 26 / np.maximum(c, 1e-3)), 0, 1)) * (1 - grey)   # as in the result the user liked
        keep *= 1 - rim * (1 - np.minimum((np.interp(L0, [0, 25, 40, 65], [5, 17, 27, 24]) if more else 0.42 * L0) / np.maximum(c, 1e-3), 1))              # orange line on the floor around the foot
        lab = np.dstack([L0, a * keep, b * keep]).astype(np.float32)
        for _ in range(3):
            rgb = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), 0, 1)
            lab[..., 0] += L0 - cv2.cvtColor(rgb, cv2.COLOR_BGR2LAB)[..., 0]
        out = np.clip(np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), 0, 1) * 255 + rng.random(lab.shape, dtype=np.float32), 0, 255).astype(np.uint8)
        on = np.maximum.reduce([grey, leaf, rim, *more]) > 0.01
        res[s] = np.where(on[..., None], out, res[s])
        seen[s] |= on
    return seen


EDGE = [(836, 1015), (849, 1030), (861, 1036.5), (950, 1031.3), (1000, 1030), (1050, 1028.7), (1100, 1027), (1174.8, 1022.5), (1175.2, 1049), (1185, 1060), (1190, 1057), (1211, 1053), (1231, 1051), (1250, 1049),
        (1300, 1047), (1350, 1044.5), (1400, 1042), (1450, 1040.5), (1500, 1038.5), (1550, 1036.5), (1600, 1034), (1625, 1032.5), (1637, 1026), (1641, 1015), (1720, 1015)]     # lower edge of the sofa


def under_sofa(res, to_lab, rng):
    """Photo 03, asked for by the user: no black shadow under the sofa. The only place where L changes.
    All boards run to one vanishing point, so the light (and, where the photo is black, the grain) comes from the same board further out."""
    k = res.shape[1] / W
    x0, y0, x1, y1 = 836, 1000, 1760, 1200
    s = np.s_[round(y0 * k):round(y1 * k), round(x0 * k):round(x1 * k)]
    lab = to_lab(res[s])
    h, w = lab.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    X, Y = xx / k + x0, yy / k + y0
    below = Y - np.interp(X[0], *np.array(EDGE).T).astype(np.float32)
    L = cv2.GaussianBlur(lab[..., 0], (0, 0), 0.7)
    floor = np.where(below > 2.5, 1, np.where(below > -5, 1 - smooth(L, 50, 68), 0)).astype(np.float32)
    things = np.zeros((h, w), np.uint8)
    pts = lambda q: np.round((np.array(q, np.float64) - (x0, y0)) * k * 16).astype(np.int32)
    for q in STAND3[2:]:
        cv2.fillPoly(things, [pts(q)], 1, shift=4)
    cv2.polylines(things, [pts([(1231, 1091), (1248, 1118), (1262, 1133), (1269, 1150)])], False, 1, round(3 * k), shift=4)
    floor *= 1 - cv2.GaussianBlur(things.astype(np.float32), (0, 0), 0.4 * k)
    reach = Y - np.interp(X[0], [836, 1100, 1250, 1500, 1640], [1036, 1030, 1040, 1038, 1031]).astype(np.float32)      # without the step at the corner
    leaf = cv2.dilate((cv2.GaussianBlur(lab[..., 1], (0, 0), 0.5 * k) < 0).astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    clean = cv2.erode(((floor > 0.95) & (below > 2.5) & ~(leaf & (X > 1600))).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    def wide(q, m, sigma):
        return cv2.GaussianBlur(q * m, (0, 0), sigma), cv2.GaussianBlur(m, (0, 0), sigma)
    low, far = [], []
    for i in range(3):
        n0, d0 = wide(lab[..., i], clean, 3 * k)
        n1, d1 = wide(lab[..., i], clean * (reach > 48), 12 * k)     # fills the places behind lamp and cable
        low.append((n0 + 1e-3 * lab[..., i]) / (d0 + 1e-3))
        n2, d2 = wide(lab[..., i], clean * (reach > 48), 3 * k)
        far.append((n2 + 0.02 * n1) / (d2 + 0.02 * d1 + 1e-6))
    zoom = 1.115
    mx, my = ((858.7 + (X - 858.7) * zoom) - x0) * k, ((588.5 + (Y - 588.5) * zoom) - y0) * k
    pick = lambda q, dx=0: cv2.remap(q, mx + dx * k, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    ok = pick(cv2.erode(clean * (reach > 48), np.ones((9, 9), np.uint8)))
    ok = np.minimum(ok, smooth(cv2.GaussianBlur(ok, (0, 0), 2.5 * k), 0.5, 1))
    fade = floor * (1 - smooth(reach, 46, 82)) * (1 - smooth(X, 1640, 1668))
    dark = 1 - smooth(cv2.GaussianBlur(low[0], (0, 0), k), 26, 40)
    new, gain = lab.copy(), None
    for i in range(3):
        goal = pick(far[i])
        if i == 0:
            lift = np.maximum(goal - low[0], 0)
            gain = np.clip((low[0] + lift) / np.maximum(low[0], 8), 1, 1.7)
            on = smooth(lift, 0, 6)                                  # colour only where there was a shadow
        grain = lab[..., i] - low[i]
        copy = lab[..., i] - cv2.GaussianBlur(lab[..., i], (0, 0), 3 * k)
        copy = ok * pick(copy) + (1 - ok) * pick(copy * clean, -60)
        grain = (1 - dark) * grain * (np.where(grain > 0, np.minimum(gain, 1.15), gain) if i == 0 else 1) + dark * copy
        base = low[i] + (lift if i == 0 else on * (goal - low[i]))
        new[..., i] += fade * (base + grain - lab[..., i])
    out = np.clip(np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1) * 255 + rng.random(new.shape, dtype=np.float32), 0, 255).astype(np.uint8)
    touched = fade * on > 0.01
    res[s] = np.where(touched[..., None], out, res[s])
    seen = np.zeros(res.shape[:2], bool)
    seen[s] = touched

    x0, y0, x1, y1 = 1025, 750, 1110, 830                        # brown triangle below the far seat
    s = np.s_[round(y0 * k):round(y1 * k), round(x0 * k):round(x1 * k)]
    lab = to_lab(res[s])
    yy, xx = np.mgrid[0:lab.shape[0], 0:lab.shape[1]].astype(np.float32)
    X, Y = xx / k + x0, yy / k + y0
    d = Y - np.interp(X[0], [1025, 1036.5, 1037, 1087, 1110], [740, 745, 774, 821, 842]).astype(np.float32)
    top = Y - np.interp(X[0], [1025, 1175], [823.5, 819]).astype(np.float32)          # near seat
    m = np.where(d > 2, 1, np.where(d > -4, 1 - smooth(cv2.GaussianBlur(lab[..., 0], (0, 0), 0.7), 62, 76), 0)).astype(np.float32) * (1 - smooth(top, -2.5, -1)) * smooth(Y, 768, 782)
    cover = cv2.GaussianBlur(m, (0, 0), 2.5 * k) + 1e-3
    low = [cv2.GaussianBlur(lab[..., i] * m, (0, 0), 2.5 * k) / cover for i in range(3)]
    lift = 0.85 * np.maximum(80 - low[0], 0)
    on = smooth(lift, 0, 8)
    for i, add in enumerate((lift, 0.85 * on * (4.5 - low[1]), 0.85 * on * (11.5 - low[2]))):
        lab[..., i] += m * add
    out = np.clip(np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), 0, 1) * 255 + rng.random(lab.shape, dtype=np.float32), 0, 255).astype(np.uint8)
    touched = m * on > 0.01
    res[s] = np.where(touched[..., None], out, res[s])
    seen[s] |= touched
    return seen


def whole_room(res, to_lab, rng):
    """Photo 05, asked for last: every cast that is still visible in the room (lamp, curtains, window frame, orange floor, seat, sofa, towel).
    L changes only in two places, as a wide smooth lift: grey shadow on the stairs with their wall, dark shadow on the floor by the sofa."""
    k = res.shape[1] / W
    before = res[round(HEM5[1] * k):round(HEM5[3] * k), round(HEM5[0] * k):round(HEM5[2] * k)].copy()
    h, w = res.shape[:2]
    lab = to_lab(cv2.resize(res, (W, H), interpolation=cv2.INTER_AREA))
    P = dict(photo05(to_lab(cv2.resize(cv2.imread(str(ROOT / "05_true.jpg")), (W, H), interpolation=cv2.INTER_AREA))))
    z = np.load(ROOT / "room05_work/masks.npz")
    part = lambda n, grow=1: cv2.GaussianBlur(cv2.dilate(cv2.resize((z[n] > 0).astype(np.float32), (W, H), interpolation=cv2.INTER_AREA), np.ones((grow, grow))), (0, 0), 0.5)
    L, a, b = (cv2.GaussianBlur(q, (0, 0), 0.6) for q in cv2.split(lab))
    leaf = P["leaf"]
    scale, shift, lift = np.ones((H, W, 2), np.float32), np.zeros((H, W, 2), np.float32), np.zeros((H, W), np.float32)
    in_ = lambda m: (m > 0.6).astype(np.float32)

    exact = lambda *qs: np.maximum.reduce([poly(q, 0.35) for q in qs])                    # red table and sofa hem, measured at full size
    legs = exact([(843.7, 880), (849.1, 880), (849, 900), (848.3, 945), (847.6, 975), (847.1, 1016), (846, 1017.6), (843, 1017.6), (842.2, 1016), (842.7, 975), (843, 945), (843.7, 900)],
                 [(895.4, 870), (901, 870), (901, 939), (895.2, 943)], [(847, 1003.6), (881.5, 1010.3), (881.5, 1013.4), (847, 1006.9)])
    far = np.zeros((H, W), np.uint8)
    for q in ([(895, 1035), (895, 1084)], [(943, 880), (943, 922)], [(1002, 850), (1005, 916)]):
        cv2.polylines(far, [np.array(q, np.int32)], False, 1, 5)
    red = np.maximum(cv2.GaussianBlur(far.astype(np.float32), (0, 0), 0.5), poly([(843, 818), (1007, 818), (1007, 884), (843, 884)], 0.5)) * smooth(a - 0.6 * b, 0, 5) * smooth(a, 14, 22)
    red = np.maximum(red, legs)
    hem = [(619, 953.4), (670, 943), (725, 931.7), (780, 919.2), (835, 906.5), (846, 903.8)]
    zone = exact(hem + [(849, 906.3), (857.5, 906.3), (862, 904), (885, 915), (890, 950), (880, 985), (880, 1035), (661.5, 1035)])
    zone *= 1 - exact([(697, 934), (712, 931), (711, 936.5), (706, 938.8), (700, 938.8)])  # black foot of the sofa
    f = np.maximum(P["floor"] * (1 - exact(hem + [(846, 893), (725, 921), (612, 943)])), zone) * (1 - red) * (1 - part("table"))
    gap = poly([(614, 940), (640, 932), (662, 1010), (650, 1015)], 0.5) * smooth(b, 13, 19)      # orange line between seat and floor
    f = np.maximum(f, gap)
    low = [blur_inside(q, in_(f), 3) for q in (lab[..., 1], lab[..., 2])]
    bright = blur_inside(lab[..., 0], in_(f), 3)
    for i, goal in enumerate(([4.3, 4.5, 4.6, 4.7, 4.6, 3.5, 2.4], [16, 17, 17.8, 17.8, 17.5, 14, 9])):
        scale[..., i] = 1 + f * (np.minimum(np.interp(bright, [20, 40, 55, 65, 72, 78, 90], goal) / np.maximum(low[i], 3), 1) - 1)

    def pull(m, lo, hi, sigma=4, share=0.95):                                           # wide colour of a cloth back between two limits
        for i in (0, 1):
            q = blur_inside(lab[..., i + 1], in_(m), sigma)
            shift[..., i] += share * m * (np.clip(q, lo[i], hi[i]) - q) * smooth(L, 15, 45)
    pull(P["brown"], (6.5, 8.5), (8, 10.5))
    pull(P["cream"], (0.5, 3.6), (1.7, 7.5), 3)
    pull(part("fur"), (0.6, 4), (1.3, 5.5), 1.5)                                         # orange patches in the fur
    own = {n: [float(np.median(lab[..., i][part(n) > 0.9])) for i in (1, 2)] for n in ("pinkish", "yellow")}
    pull(part("pinkish"), (own["pinkish"][0] - 0.5, own["pinkish"][1] - 0.5), (own["pinkish"][0] + 0.5, own["pinkish"][1] + 0.5), 3, 0.85)
    pull(part("yellow"), (own["yellow"][0] - 1, -99), (own["yellow"][0] + 1, 99), 2, 0.8)   # orange patches; folds keep their own depth
    rim = part("blue", 9) * (1 - part("blue")) * np.maximum(P["cream"], P["brown"]) * smooth(-b, -3, 1) * (1 - smooth(np.hypot(a, b), 9, 15))   # not its own corners
    shift[..., 1] += rim * np.maximum(5 - lab[..., 2] - shift[..., 1], 0)                  # its blue glow on the cloth beside it

    bench = poly([(505, 712), (560, 706), (640, 700), (718, 696), (742, 700), (742, 726), (718, 733), (640, 736), (640, 725), (505, 727)], 0.5) * (1 - leaf) * (1 - P["cream"]) * smooth(b, 4, 9)
    pull(bench, (4, 14), (6, 19), 2)                                                     # wood bench at the window, lit orange
    m = part("table") * (1 - part("vase", 5)) * (1 - leaf)                                # orange blotches on the wood table
    mid = [float(np.median(lab[..., i][m > 0.9])) for i in (1, 2)]
    pull(m, (mid[0] - 1, mid[1] - 1.5), (mid[0] + 0.3, mid[1] + 1), 2, 0.8)
    edge = poly([(618, 940), (642, 940), (748, 1200), (712, 1200)], 0.5) * (1 - f) * smooth(-b - shift[..., 1], -5, -1)
    shift[..., 1] += edge * np.maximum(7 - lab[..., 2] - shift[..., 1], 0)               # blue line on the edge of the seat
    shade = part("shade", 5)
    lit = shade * smooth(b, 12, 18) * smooth(L, 54, 62) * poly([(415, 505), (555, 505), (555, 545), (415, 545)], 0.5)
    view = np.maximum(part("window", 5), poly([(275, 455), (822, 485), (822, 640), (275, 640)], 0.5) * (1 - P["white"]))
    view = view * (1 - np.maximum.reduce([leaf, P["cream"], P["floor"], P["brown"], part("cabinet", 3), part("bench", 3), part("pot", 3), part("pinkish"), part("fur"), part("yellow"), lit, bench]))
    pale = view * np.maximum(1 - smooth(np.hypot(a, b), 9, 15), smooth(-b, 0, 3))       # window blue and violet; trees and bricks outside stay
    frame = poly([(482, 470), (522, 470), (522, 640), (482, 640)], 0.5) * view
    pots = poly([(0, 600), (105, 600), (105, 955), (0, 955)], 0.5) * (1 - leaf) * (1 - P["cream"]) * (1 - smooth(b, 3, 8))
    towel = poly([(738, 765), (858, 765), (858, 806), (738, 806)], 0.5) * smooth(-b, -1, 2) * smooth(L, 60, 70)
    corner = poly([(245, 590), (320, 590), (320, 735), (245, 735)], 0.5) * (1 - leaf) * smooth(-b, 0, 3)
    corner = np.maximum(corner, poly([(278, 455), (335, 455), (335, 485), (278, 485)], 0.5) * smooth(-b, 0, 3))
    grey = np.maximum.reduce([0.95 * shade * (1 - lit), 0.93 * part("pole", 5) * (1 - leaf) * (1 - P["cream"]) * (1 - P["brown"]) * (1 - lit), 0.93 * P["curtain"], 0.9 * pale, 0.9 * frame, 0.85 * pots, 0.9 * towel, 0.9 * corner])
    scale *= (1 - np.maximum(grey, 0.6 * lit))[..., None]
    shift *= (1 - grey)[..., None]

    wide_ = lambda q: poly(q, 0.5)
    c = np.hypot(a, b)
    def to_wood(m, ga, gb):                                                              # orange down to a wood colour, never up
        for i, (q, g) in enumerate(((a, ga), (b, gb))):
            scale[..., i] = scale[..., i] * (1 - m) + m * np.minimum(scale[..., i], np.clip(g / np.maximum(q, 1), 0, 1))
    halo = wide_([(600, 900), (822, 805), (1015, 805), (1015, 1200), (640, 1200)]) * smooth(b, 19, 24) * (1 - red) * (1 - part("table")) * (1 - leaf) * (1 - part("vase", 5)) * (1 - P["brown"])
    halo *= 1 - wide_([(995, 805), (1015, 805), (1015, 860), (995, 860)])                # flowers
    to_wood(halo, 4.7, 17.8)                                                                 # orange rim around the red legs
    skirt = np.zeros((H, W), np.uint8)
    for q in ([(900, 780), (913, 783), (936, 779), (999, 801)], [(988, 814), (1008, 819)], [(1041, 813), (1129, 799)], [(1146, 800), (1187, 812)]):
        cv2.polylines(skirt, [np.array(q, np.int32)], False, 1, 8)
    skirt = cv2.GaussianBlur(skirt.astype(np.float32), (0, 0), 0.6) * smooth(b, 5, 10) * (1 - leaf) * (1 - smooth(a, 20, 27))
    to_wood(skirt, 4, 13)
    pillars = part("cabinet", 5) * (1 - leaf) * smooth(b, 8, 14)
    for i, g in ((0, 6.8), (1, 23)):                                                     # red wood beside the stairs: calm brown
        q = blur_inside(lab[..., i + 1], in_(pillars), 4)
        scale[..., i] *= 1 + pillars * (np.minimum(g / np.maximum(q, 3), 1) - 1)
    side = wide_([(819, 640), (831, 640), (834, 744), (821, 738)]) * (1 - leaf) * (1 - smooth(L, 80, 88)) * (1 - smooth(b, 8, 16))
    shift[..., 0] += side * np.maximum(5 - a, 0)
    shift[..., 1] += side * np.maximum(17 - b, 0)                                        # window blue on its edge
    hatch = wide_([(855, 738), (915, 738), (915, 772), (855, 762)]) * (1 - pillars) * (1 - leaf) * (1 - P["white"])
    to_wood(hatch, 5, 15)                                                                # small opening in the floor at the stairs
    outside = wide_([(640, 727), (720, 727), (720, 741), (640, 754)]) * (1 - bench) * (1 - f) * (1 - leaf) * (1 - P["cream"])
    things = np.maximum.reduce([part("statue", 3), part("tv", 3), part("screen", 3)])
    things *= 1 - wide_([(1540, 408), (1572, 408), (1572, 474), (1545, 474)])            # empty corner of the shelf box
    boxes = np.maximum(wide_([(1404, 440), (1570, 412), (1570, 550), (1407, 556)]), wide_([(1184, 562), (1402, 553), (1402, 624), (1348, 618), (1348, 664), (1184, 661)]))
    rest = wide_([(1187, 383), (1800, 200), (1800, 1010), (1187, 850)])
    pale_ = np.maximum(boxes * (1 - wide_([(1460, 477), (1542, 477), (1542, 547), (1460, 547)]) * smooth(c, 17, 23)), rest * (1 - smooth(c, 9, 14))) * (1 - things) * np.maximum(smooth(L, 40, 50), wide_([(1540, 408), (1572, 408), (1572, 474), (1545, 474)]))
    sheen = rest * (1 - np.maximum(part("tv", 3), part("screen", 3))) * smooth(-b, 0, 3) * (1 - smooth(L, 60, 70))              # window blue on the black things
    buds = wide_([(1035, 775), (1115, 775), (1115, 818), (1035, 818)]) * smooth(-b, 0, 2)
    scale *= (1 - np.maximum.reduce([0.88 * outside, 0.93 * pale_, 0.8 * sheen, 0.9 * buds]))[..., None]
    shift *= (1 - np.maximum.reduce([outside, pale_]))[..., None]

    plain = wide_([(868, 754), (912, 747), (912, 772), (888, 763)]) * smooth(L, 64, 71) * (1 - pillars)
    scale *= (1 - 0.85 * plain)[..., None]                                               # white slab in the floor opening, lit yellow
    tip = wide_([(900, 626), (922, 626), (922, 642), (900, 642)]) * smooth(L, 45, 60) * (1 - leaf) * (1 - smooth(c, 24, 32))
    white = P["white"] * (1 - smooth(c, 6, 11)) * (1 - leaf)
    at = lambda q: poly([(1190 + 0.41 * u, 400 + 0.41 * v) for u, v in q], 0.5)          # shelf, measured on a crop
    pot = at([(348, 95), (356, 78), (384, 64), (384, 54), (424, 54), (424, 62), (450, 80), (457, 98), (450, 118), (430, 127), (380, 131), (356, 128)])
    deer = at([(666, 357), (664, 305), (690, 268), (752, 258), (762, 232), (775, 208), (800, 198), (812, 210), (824, 245), (832, 260), (850, 260), (846, 274), (806, 308), (822, 352), (790, 352), (770, 320), (716, 320), (712, 357)])
    bronze = at([(24, 402), (24, 380), (62, 376), (84, 312), (92, 300), (80, 250), (82, 230), (104, 230), (134, 246), (144, 210), (164, 206), (184, 214), (186, 246), (221, 350), (221, 395)])
    bowl = at([(48, 556), (290, 556), (290, 600), (240, 622), (60, 616)])
    here = at([(0, 180), (221, 156), (221, 405), (0, 408)])
    dog = wide_([(1290, 710), (1352, 710), (1352, 766), (1290, 766)]) * (1 - np.maximum(part("tv", 3), part("screen", 3)))
    around = np.maximum(here * (1 - bronze), wide_([(1404, 440), (1570, 412), (1570, 550), (1407, 556)]) * (1 - deer))
    around = np.maximum(around, wide_([(1326, 412), (1385, 412), (1385, 456), (1326, 460)]) * (1 - pot) * (1 - smooth(c, 22, 30)))
    around = around * (1 - part("tv", 3))
    scale *= (1 - np.maximum.reduce([0.95 * around, 0.9 * bowl, 0.7 * white, 0.9 * tip, 0.6 * bronze, 0.45 * pot, 0.55 * dog]))[..., None]
    scale[..., 1] *= 1 - 0.45 * deer                                                     # gold without the green
    shift[..., 0] += deer * np.maximum(1 - a * scale[..., 0], 0) * 0.85
    shift *= (1 - np.maximum.reduce([around, bowl, tip, plain]))[..., None]

    behind = wide_([(862, 600), (919, 600), (919, 745), (862, 745)]) * smooth(a, 7, 12) * (1 - leaf) * (1 - P["white"])
    to_wood(behind, 6.8, 23)                                                             # red wood between the hanging leaves
    shoe = wide_([(849, 896), (859, 896), (859, 907), (849, 907)]) * (1 - smooth(L, 30, 45))
    scale *= (1 - 0.9 * shoe)[..., None]                                                 # violet foot of the sofa
    folds = wide_([(738, 744), (860, 744), (860, 806), (738, 806)]) * P["cream"]
    shift[..., 1] -= folds * 0.75 * np.maximum(b * scale[..., 1] + shift[..., 1] - 8.5, 0)
    corner_ = wide_([(859, 903.5), (905, 891), (909, 897), (863, 909)]) * (1 - red) * (1 - shoe) * (1 - smooth(L, 72, 78)) * (1 - smooth(b, 9, 14))
    for i, g in ((0, 4.4), (1, 16)):
        shift[..., i] += corner_ * 0.9 * (g - lab[..., i + 1] * scale[..., i] - shift[..., i])
    f = f * (1 - np.maximum(plain, corner_))
    la, lb = (blur_inside(lab[..., i + 1] * scale[..., i] + shift[..., i], in_(f), 3) for i in (0, 1))      # one wood colour on the whole floor
    want = np.interp(bright, [20, 60, 76, 84, 92], [16.5, 17.4, 16.6, 13, 9]).astype(np.float32)
    shift[..., 0] += f * 0.85 * (0.262 * want - la)
    shift[..., 1] += f * 0.85 * (want - lb)
    hall = wide_([(780, 733), (912, 733), (912, 775), (780, 775)]) * (1 - f) * (1 - np.maximum.reduce([pillars, leaf, P["white"], plain, part("pot", 3), P["cream"], side])) * smooth(b, 17, 22)
    to_wood(hall, 4.6, 17)

    tube = np.zeros((H, W), np.uint8)
    cv2.polylines(tube, [np.array([(714, 722), (716, 755), (722, 761), (738, 754), (744, 734)], np.int32)], False, 1, 5)
    things_ = np.maximum.reduce([pillars, behind, leaf, plain, part("pot", 5), P["cream"], P["brown"], P["white"], bench, tube.astype(np.float32), wide_([(846, 725), (854, 725), (854, 744), (861, 748), (857, 753), (842, 753), (840, 748), (846, 744)])])
    landing = cv2.GaussianBlur(wide_([(800, 733), (914, 733), (914, 772), (880, 768), (850, 772), (800, 758)]), (0, 0), 3) * wide_([(796, 737), (822, 740), (862, 742), (868, 737), (914, 737), (914, 780), (796, 780)]) * (1 - things_)
    sill = wide_([(640, 756), (700, 747), (755, 739), (806, 733), (822, 741), (790, 760), (640, 775)]) * (1 - things_) * smooth(L, 62, 70)
    for i, g in ((0, 3.3), (1, 13.5)):                                                   # floor where the stairs go down: light wood, no brown; grey strip at the window gets the same
        q = lab[..., i + 1] * scale[..., i] + shift[..., i]
        shift[..., i] += np.minimum(landing * np.minimum(g - q, 0) + sill * 0.8 * np.maximum(g - q, 0) + 0, 99)
    base = cv2.bilateralFilter(lab[..., 0], 0, 12, 5)
    stairs = P["white"] * poly([(860, 447), (1028, 380), (1132, 398), (1150, 392), (1187, 383), (1187, 850), (1010, 822), (909, 784), (909, 742), (918.5, 730), (918.5, 495)], 0.7) * smooth(L, 50, 62)
    lift += stairs * 0.55 * np.maximum(88 - base, 0)
    x, y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    near = 1 - smooth(x, 940, 1010)
    steps = wide_([(905, 778), (1187, 790), (1230, 835), (1190, 880), (1010, 880), (905, 815)])
    steps = cv2.GaussianBlur(steps, (0, 0), 14) * f
    lift += steps * 0.65 * np.maximum(70 - blur_inside(lab[..., 0], in_(f), 5), 0)       # brown shade on the floor by the stairs
    door = f * wide_([(630, 725), (930, 725), (930, 800), (906, 862), (860, 850), (630, 800)])       # white window shine on the floor
    lift -= door * 0.62 * np.maximum(lab[..., 0] - 72, 0)
    pale_floor = door * smooth(lab[..., 0], 74, 84)
    for i, g in ((0, 4.5), (1, 15.5)):
        shift[..., i] += pale_floor * 0.85 * np.maximum(g - cv2.GaussianBlur(lab[..., i + 1] * scale[..., i], (0, 0), 1), 0)
    lift += landing * 0.7 * np.maximum(68 - cv2.bilateralFilter(lab[..., 0], 0, 12, 4), 0)
    lift += f * near * smooth(y, 850, 880) * 0.78 * np.maximum(68 - blur_inside(lab[..., 0], in_(f), 1.6), 0)

    glare = np.maximum(view, P["curtain"]) * (1 - part("shade"))
    lift -= glare * 0.5 * np.maximum(lab[..., 0] - 80, 0)                                # white glare of the window; frames and trees stay
    box = poly([(255, 597), (316, 597), (316, 692), (255, 692)], 0.5) * (1 - leaf) * (1 - P["cream"]) * smooth(L, 70, 80) * smooth(b, 2, 5)
    scale *= (1 - 0.75 * box)[..., None]
    green = cv2.resize(leaf, (w, h), interpolation=cv2.INTER_LINEAR)
    big = lambda q: cv2.resize(q, (w, h), interpolation=cv2.INTER_LINEAR)
    scale, shift, lift = big(scale), big(shift), big(lift)
    seen = (np.abs(scale - 1).max(2) > 0.01) | (np.abs(shift).max(2) > 0.05) | (np.abs(lift) > 0.05) | (green > 0.01)
    seeds = rng.integers(0, 2**31, h // 512 + 1)

    def strip(y0):
        noise = np.random.default_rng(seeds[y0 // 512])
        s = slice(y0, y0 + 512)
        new = to_lab(res[s])
        new[..., 0] = np.minimum(new[..., 0] + lift[s], np.maximum(new[..., 0], 97))
        L0 = new[..., 0].copy()
        new[..., 1:] = new[..., 1:] * scale[s] + shift[s]
        g, aa = green[s], new[..., 1]                                                    # leaves as in photo 02: blue light off, less neon
        bb = new[..., 2] + 0.8 * g * np.maximum(0.75 * np.abs(aa) + 1 - new[..., 2], 0)
        c = np.hypot(cv2.GaussianBlur(aa, (0, 0), 1), cv2.GaussianBlur(bb, (0, 0), 1))
        cut = 1 - g * np.clip(0.35 * (1 - 26 / np.maximum(c, 1e-3)), 0, 1)
        new[..., 1], new[..., 2] = aa * cut, bb * cut
        for _ in range(3):
            rgb = np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1)
            new[..., 0] += L0 - cv2.cvtColor(rgb, cv2.COLOR_BGR2LAB)[..., 0]
        out = np.clip(np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1) * 255 + noise.random(new.shape, dtype=np.float32), 0, 255).astype(np.uint8)
        res[s] = np.where(seen[s][..., None], out, res[s])
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(strip, range(0, h, 512)))
    return seen | lamp_haze(res, to_lab, rng) | hem_line(res, before, big(part("table")), to_lab, rng) | clean_edges(res, z, to_lab, rng)


SKIRT5 = [[(911, 781), (936.5, 778.1), (960, 785.7), (997.7, 798.7), (997.7, 802), (960, 789.2), (952, 786.3), (936, 780.8), (911, 783.7)], [(1000.5, 816.3), (1009.7, 815), (1009.7, 818.1), (1000.4, 819.3)],
          [(1041, 810), (1090.3, 802.6), (1128.3, 796.9), (1128.3, 799.9), (1090.3, 805.6), (1041, 813)], [(1146.5, 798.2), (1185.3, 807.9), (1185.3, 811.9), (1146.5, 800.7)]]      # moulding with its dark line, measured at full size


def clean_edges(res, z, to_lab, rng):
    """Photo 05, at full size: brown line where stairs and wall meet the floor; red wood and pale fringes between the hanging leaves;
    yellow glow on the wall around the other leaves."""
    k = res.shape[1] / W
    seen = np.zeros(res.shape[:2], bool)
    for x0, y0, x1, y1 in ((900, 765, 1195, 830), (840, 555, 922, 748), (0, 280, 660, 960)):
        s = np.s_[round(y0 * k):round(y1 * k), round(x0 * k):round(x1 * k)]
        lab = to_lab(res[s])
        h, w = lab.shape[:2]
        L, a, b = (cv2.GaussianBlur(q, (0, 0), 0.25 * k) for q in cv2.split(lab))
        c = np.hypot(a, b)
        pts = lambda q: np.round((np.array(q, np.float64) - (x0, y0)) * k * 16).astype(np.int32)
        new = lab.copy()
        if y0 == 765:
            m = np.zeros((h, w), np.uint8)
            for q in SKIRT5:
                cv2.fillPoly(m, [pts(q)], 1, shift=4)
            m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.22 * k) * (1 - smooth(c, 24, 30)) * (1 - smooth(-a, 3, 6))
            foot = np.zeros((h, w), np.uint8)                                             # steel foot of the rail, orange from the floor
            cv2.fillPoly(foot, [pts([(1128.5, 794), (1146.3, 794), (1146.3, 801), (1141, 803.4), (1133, 803.2), (1129, 800.5)])], 1, shift=4)
            foot = cv2.GaussianBlur(foot.astype(np.float32), (0, 0), 0.2 * k)
            m *= 1 - foot
            new[..., 0] += m * 0.75 * np.maximum(76 - lab[..., 0], 0)
            new[..., 1:] *= (1 - np.maximum(0.85 * m, 0.85 * foot))[..., None]
        elif y0 == 555:
            green = smooth(-a, 1, 4)
            wood = smooth(a, 1, 5) * (1 - green)
            new[..., 1] -= wood * np.maximum(a - 6, 0)
            new[..., 2] -= wood * np.maximum(b - 21, 0)
            new[..., 1:] *= (1 - 0.85 * smooth(L, 74, 82) * (1 - smooth(c, 24, 32)))[..., None]
            m = np.ones((h, w), np.float32)
        else:
            plant = cv2.resize((z["plant"] > 0).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
            others = cv2.resize(np.any([z[n] > 0 for n in ("sofa", "white1", "white2", "white3", "pinkish", "fur", "yellow", "blue", "shade", "pole", "bench")], axis=0).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
            ring = (cv2.dilate(plant, np.ones((19, 19), np.uint8)) * (1 - cv2.dilate(others, np.ones((3, 3), np.uint8)))).astype(np.float32)[y0:y1, x0:x1]
            ring = cv2.resize(cv2.GaussianBlur(ring, (0, 0), 0.8), (w, h), interpolation=cv2.INTER_LINEAR)
            m = ring * smooth(L, 70, 77) * (1 - smooth(c, 13, 20)) * smooth(cv2.GaussianBlur(L, (0, 0), 1.5 * k), 66, 73)
            new[..., 1:] *= (1 - 0.88 * m)[..., None]
        out = np.clip(np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1) * 255 + rng.random(new.shape, dtype=np.float32), 0, 255).astype(np.uint8)
        on = np.abs(new - lab).max(2) > 0.15
        res[s] = np.where(on[..., None], out, res[s])
        seen[s] |= on
    return seen


def hem_line(res, before, table, to_lab, rng):
    """Photo 05: the narrow strip along the sofa hem and the legs of the red table once more, at full size, from the picture before whole_room.
    Masks made at 1800 px leave steps there."""
    k = res.shape[1] / W
    x0, y0, x1, y1 = HEM5
    s = np.s_[round(y0 * k):round(y1 * k), round(x0 * k):round(x1 * k)]
    old, now = to_lab(before), to_lab(res[s])
    pts = lambda q: np.round((np.array(q, np.float64) - (x0, y0)) * k * 16).astype(np.int32)
    def area(*qs):
        m = np.zeros(old.shape[:2], np.uint8)
        for q in qs:
            cv2.fillPoly(m, [pts(q)], 1, shift=4)
        return cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.2 * k)
    hem = [(618.5, 953.1), (670, 942.7), (715, 933.2), (725, 931.4), (780, 918.8), (835, 906), (843.7, 903.4)]
    legs = area([(843.7, 880), (849.1, 880), (849, 900), (848.3, 945), (847.6, 975), (847.1, 1016), (846, 1017.6), (843, 1017.6), (842.2, 1016), (842.7, 975), (843, 945), (843.7, 900)],
                [(895.4, 870), (901, 870), (901, 939), (895.2, 943)], [(847, 1003.6), (881.5, 1010.3), (881.5, 1013.4), (847, 1006.9)])
    foot = area([(696, 936.5), (712, 933), (711, 936.8), (706, 938.8), (700, 938.8)])
    floor = area(hem + [(849, 906.3), (857.5, 906.3), (905, 912), (905, 1050), (668, 1050), (629, 975)]) * (1 - legs) * (1 - foot)
    sofa = area(hem + [(843.7, 890), (725, 918), (612, 940)])
    inside = (floor > 0.8).astype(np.float32)
    low = [blur_inside(old[..., i], inside, q * k) for i, q in enumerate((1.6, 3, 3))]
    new = old.copy()
    new[..., 0] += floor * 0.78 * np.maximum(68 - low[0], 0)
    lit = low[0] + 0.78 * np.maximum(68 - low[0], 0)                                      # no dark line along the hem, no white rim at the seat
    yy, xx = np.mgrid[0:old.shape[0], 0:old.shape[1]].astype(np.float32)
    X, Y = xx / k + x0, yy / k + y0
    under = Y - np.interp(X[0], *np.array(hem).T).astype(np.float32)
    strip = smooth(under, -1.6, -0.6) * (1 - smooth(under, 3, 5)) * (1 - smooth(X, 842, 844)) * smooth(X, 617, 619) * (1 - foot)
    new[..., 0] += strip * np.maximum(lit - 5 - new[..., 0], 0) * 0.92
    floor = np.maximum(floor, strip * (1 - smooth(old[..., 0], 60, 72)))
    rim = X - np.interp(Y[:, 0], [953, 975, 1035, 1050], [619, 630, 660.8, 668]).astype(np.float32)[:, None]
    rim = smooth(rim, -2, -1) * (1 - smooth(rim, 3, 5)) * smooth(Y, 950, 954)
    new[..., 0] -= rim * np.maximum(new[..., 0] - 64, 0) * 0.9
    for i, g in ((1, 4.6), (2, 17.4)):
        c = old[..., i] * np.minimum(g / np.maximum(low[i], 3), 1)
        cream = np.clip(old[..., i], *((0.5, 1.7), (3.6, 7.5))[i - 1])
        new[..., i] = floor * c + (1 - floor) * (sofa * cream + (1 - sofa) * old[..., i])
        new[..., i] = np.where(foot > 0.5, 0.2 * old[..., i], new[..., i])
    near = np.zeros(old.shape[:2], np.uint8)
    for q in (hem, [(619, 953), (630, 975), (660.8, 1035)], [(846.4, 900), (844.7, 1017)], [(898.2, 905), (898.1, 941)], [(847, 1005), (882, 1012)]):
        cv2.polylines(near, [pts(q)], False, 1, round(9 * k), shift=4)
    near = cv2.GaussianBlur(near.astype(np.float32), (0, 0), 0.8 * k) * (1 - table[s]) * np.clip(floor + legs + sofa + foot, 0, 1)
    new = now + near[..., None] * (new - now)
    out = np.clip(np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1) * 255 + rng.random(new.shape, dtype=np.float32), 0, 255).astype(np.uint8)
    res[s] = np.where(near[..., None] > 0.01, out, res[s])
    seen = np.zeros(res.shape[:2], bool)
    seen[s] = near > 0.01
    return seen


HEM5 = (600, 885, 905, 1050)
CLOTH5 = [(420.2, 466), (430.6, 463.2), (449, 462.3), (470, 462.8), (484, 463.7), (507, 465.7), (530, 469), (549, 473.6), (548.7, 530.2), (522.4, 526.4), (499.4, 524.6), (476, 523.8), (453.5, 523.8), (430.6, 524.6), (420.3, 525.7)]


def lamp_haze(res, to_lab, rng):
    """Photo 05: white window haze on both sides of the lamp shade. The wide L goes to that of the middle of the shade,
    the weave gets back the contrast that the haze took."""
    k = res.shape[1] / W
    x0, y0, x1, y1 = 405, 450, 565, 545
    s = np.s_[round(y0 * k):round(y1 * k), round(x0 * k):round(x1 * k)]
    lab = to_lab(res[s])
    m = np.zeros(lab.shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round((np.array(CLOTH5) - (x0, y0)) * k * 16).astype(np.int32)], 1, shift=4)
    inside = m.astype(np.float32)
    low = blur_inside(lab[..., 0], inside, 1.2 * k)
    goal = 40.5
    haze = np.maximum(low - goal - 1.5, 0)
    gain = np.clip((100 - goal) / np.maximum(100 - low, 20), 1, 2.2)
    soft = cv2.GaussianBlur(inside, (0, 0), 0.25 * k)
    new = lab.copy()
    haze -= 0.6 * np.maximum(goal - 1 - low, 0)                                           # dark clouds beside the haze
    fine = (lab[..., 0] - low) * cv2.erode(m, np.ones((9, 9), np.uint8))
    xx, yy = np.meshgrid(np.arange(m.shape[1], dtype=np.float32), np.arange(m.shape[0], dtype=np.float32))
    side = np.where(xx < m.shape[1] / 2, 32, -32).astype(np.float32) * k                  # where the haze swallowed the weave: that of the cloth beside it
    weave = cv2.remap(fine, xx + side, yy, cv2.INTER_LINEAR) * smooth(low - goal, 2, 14) * 0.8
    new[..., 0] = lab[..., 0] + soft * (low - haze + gain * (lab[..., 0] - low) + weave - lab[..., 0])
    new[..., 0] = np.clip(new[..., 0], 8, 100)
    out = np.clip(np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1) * 255 + rng.random(new.shape, dtype=np.float32), 0, 255).astype(np.uint8)
    on = (soft > 0.01) & (np.abs(new[..., 0] - lab[..., 0]) > 0.05)
    res[s] = np.where(on[..., None], out, res[s])
    seen = np.zeros(res.shape[:2], bool)
    seen[s] = on
    return seen


CEILING6 = [(632, 0), (597, 100), (553, 200), (505, 300), (475.5, 362), (475.5, 365), (500, 368.6), (550, 375.8), (600, 382.8), (650, 391.2), (699, 398), (721, 385), (831, 317.5), (920, 264.5), (1140, 133.5), (1375, 0)]
BRICK6 = [(1075, 665), (1130, 669), (1285, 683), (1462, 695), (1462, 1136), (1443, 1160), (1428, 1159), (1400, 1146), (1340, 1118), (1262, 1081), (1230, 1064), (1185, 1043), (1140, 1018), (1105, 1000), (1080, 985), (1036, 961), (1007, 943), (1010, 905), (1040, 830), (1075, 790)]
MAT6 = [(1402, 1200), (1412, 1189), (1424, 1181), (1430, 1172), (1441, 1160), (1447, 1152), (1452, 1143), (1463, 1132), (1480, 1136), (1500, 1149), (1545, 1170), (1600, 1200)]
LOW6 = [[(0, 226), (19, 246), (59, 289), (99, 333), (112, 345), (100, 352), (80, 364), (0, 364)], [(0, 862), (40, 838), (57, 855), (59, 875), (64, 897), (71, 911), (50, 918), (34, 924), (22, 928), (0, 943)]]
SPOT6 = [[(1262, 550), (1271, 550), (1271, 590), (1262, 590)], [(918, 570), (933.5, 570), (933.5, 592), (918, 592)], [(714, 394), (725, 394), (725, 406), (714, 406)]]


def patio(res, to_lab, rng):
    """Photo 06: the dark patch with its border on the ceiling evened out in L; last casts on mat, low bricks and the neighbour's boards (a/b)."""
    h, w = res.shape[:2]
    k = w / W
    lab = to_lab(cv2.resize(res, (W, H), interpolation=cv2.INTER_AREA))
    a, b = lab[..., 1], lab[..., 2]
    # ceiling: one smooth surface through its own brightness; dots and grain are smaller than the median window and stay
    ceil = outline(CEILING6)
    inside = cv2.erode((ceil > 0.99).astype(np.uint8), np.ones((3, 3)))
    low = lab[..., 0].copy()
    near = cv2.distanceTransformWithLabels(1 - inside, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)[1]
    first = np.zeros(near.max() + 1, np.float32)
    first[near[inside > 0]] = low[inside > 0]
    low = first[near]                                      # beyond the edge: the nearest ceiling value, so the median sees no wall
    med = cv2.GaussianBlur(cv2.medianBlur((low * 256).astype(np.uint16), 5).astype(np.float32) / 256, (0, 0), 0.6)
    y, x = np.mgrid[:H, :W].astype(np.float32)
    x, y = (x - 850) / 400, (y - 180) / 200
    terms = np.stack([x ** i * y ** j for i in range(4) for j in range(4 - i)], -1)
    fit = np.linalg.lstsq(terms[inside > 0], med[inside > 0], rcond=None)[0]
    goal_l = (terms @ fit).astype(np.float32)
    lift = ceil * (goal_l - med)
    # colours: (weight, factor on a/b) and a blue light shift for the bricks
    leaf = np.maximum(smooth(a - b, 6, 11) * smooth(a, 10, 15), smooth(-a, 4, 7))
    mute = np.maximum.reduce([0.85 * outline(MAT6), 0.75 * np.maximum(*(outline(q) for q in LOW6)) * (1 - cv2.GaussianBlur(leaf, (0, 0), 0.6)), 0.92 * np.maximum.reduce([outline(q) for q in SPOT6])])
    brick = outline(BRICK6) * (1 - smooth(-a, 3, 7))
    on = (brick > 0.9).astype(np.float32)
    wide = blur_inside(b, on, 22)
    goal = np.percentile(wide[on > 0], 80)
    warm = 0.85 * brick * np.maximum(goal - wide, 0)
    print(f"  ceiling lift {lift[inside > 0].min():.1f}..{lift[inside > 0].max():.1f}, bricks b {np.percentile(wide[on > 0], 5):.1f} -> {goal:.1f}")
    up = lambda q: cv2.resize(q.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    lift, mute, warm = up(lift), up(mute), up(warm)
    # the old border at full size, or a hair line of it stays; dots, hooks and the outer edges keep the coarse value
    c = np.s_[:round(400 * k), round(470 * k):round(1380 * k)]
    rough = up(med)[c]
    fine_l = cv2.GaussianBlur(to_lab(res[c])[..., 0], (0, 0), 3)
    keep = np.maximum(cv2.dilate(smooth(np.abs(fine_l - rough), 1.8, 3), np.ones((9, 9))), 1 - smooth(up(cv2.GaussianBlur(cv2.erode(ceil, np.ones((7, 7))), (0, 0), 1))[c], 0.5, 1))
    lift[c] += up(ceil)[c] * (1 - cv2.GaussianBlur(keep.astype(np.float32), (0, 0), 3)) * (rough - fine_l)
    seen = (np.abs(lift) > 0.02) | (mute > 0.01) | (warm > 0.02)
    for y0 in range(0, h, 512):
        s = slice(y0, y0 + 512)
        if not seen[s].any():
            continue
        new = to_lab(res[s])
        new[..., 0] += lift[s]
        new[..., 1:] *= (1 - mute[s])[..., None]
        new[..., 2] += warm[s]
        L0 = new[..., 0].copy()
        for _ in range(3):
            rgb = np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1)
            new[..., 0] += L0 - cv2.cvtColor(rgb, cv2.COLOR_BGR2LAB)[..., 0]
        out = np.clip(np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1) * 255 + rng.random(new.shape, dtype=np.float32), 0, 255).astype(np.uint8)
        res[s] = np.where(seen[s][..., None], out, res[s])
    return seen


TEAL6 = [(57, 818), (110, 812), (195, 802), (182, 879), (189.6, 943.5), (160, 949.5), (140, 953), (125, 955), (110, 954.8), (103, 953.6), (97, 951), (94.5, 947.5), (90, 942), (85, 936.5), (78, 926), (73, 916), (70.5, 909), (66, 900), (63, 890), (60.5, 880), (58, 860)]
POT6 = [(180, 862), (182, 879), (183.5, 890), (186.5, 910), (188.5, 930), (189.6, 943), (191, 952), (195, 961), (196, 967), (200, 981), (203, 985), (210, 985.5), (217, 982.5), (219, 977), (220.5, 970.5), (232, 971), (245, 970), (256, 967.5),
        (262, 966.5), (263.5, 971), (264, 976), (267, 980), (271, 981), (278, 978.5), (282, 974), (284, 968), (285.5, 958.5), (290, 955), (294.5, 953.5), (298, 957), (302, 957.5), (308, 954), (311, 949), (313, 938), (317, 932), (320, 922), (321.5, 900), (323, 875), (324.5, 855)]
TABLE6 = [(0, 950), (19, 931), (43, 918), (72, 908.5), (200, 880), (324, 868), (384, 858.8), (480, 844.4), (509, 842), (530, 842), (540, 844), (548, 851), (575, 846.5), (605, 844.5), (625, 846.5), (640, 853), (660, 868), (680, 887), (697, 904.5), (706, 916), (707, 925),
          (707, 941), (703, 949), (697, 957), (685, 967), (672, 973), (650, 979), (600, 991), (513, 1013), (500, 1017), (450, 1030), (400, 1043), (350, 1056), (300, 1070), (250, 1084), (190, 1101), (135, 1115.5), (110, 1123), (62, 1136), (0, 1152)]
TOP6 = [(0, 962), (19, 934), (43, 920), (72, 911), (200, 885), (324, 871), (384, 861), (480, 847), (509, 844.5), (530, 845), (546, 853), (601, 922), (602, 930), (598, 937), (590, 943.5), (580, 950), (560, 958), (520, 968), (480, 977.5), (440, 987.5), (400, 998), (360, 1008), (320, 1018), (280, 1027.5), (240, 1037), (200, 1046.5), (160, 1056.5), (120, 1066), (80, 1075), (40, 1084.5), (0, 1094)]
WALLS6 = [[(262, 474), (355, 480), (445, 485.6), (498, 489.5), (567, 496), (713, 506.5), (713, 521), (732, 521), (732, 628), (722, 632), (722, 636.5), (716, 680), (712, 671), (597, 673), (595, 676), (445, 684), (440, 700), (440, 722), (340, 728), (325, 715), (290, 708), (165, 712), (165, 520), (200, 505), (240, 490)],
          [(722, 635.5), (800, 641.5), (850, 645.5), (900, 649.5), (1000, 658.5), (1085, 664), (1130, 668), (1285, 681), (1400, 688), (1461, 690), (1461, 1136), (1443, 1160), (1428, 1159), (1400, 1146), (1340, 1118), (1262, 1081), (1230, 1064), (1185, 1043), (1140, 1018),
           (1105, 1000), (1080, 985), (1036, 961), (1007, 943), (1007, 885), (930, 740), (923, 706), (825, 689), (760, 679), (754, 690), (738, 744), (722, 742), (716, 680)]]
SOFA6 = [(445, 685), (595, 677), (597, 674), (712, 672), (717, 742), (740, 755), (748, 722), (755, 690), (760, 681), (825, 691), (922, 707), (924, 735), (880, 845), (795, 863), (745, 879), (737, 873), (633, 801.5), (477, 823), (468, 807), (466, 777), (463, 770), (447, 717)]
LEAVES6 = [[(0, 350), (165, 380), (262, 478), (240, 600), (345, 712), (365, 850), (325, 880), (180, 890), (57, 865), (0, 870)], [(840, 690), (1085, 690), (1085, 860), (1010, 945), (900, 905), (840, 885)], [(440, 625), (722, 610), (716, 672), (597, 675), (440, 686)]]
DOOR6 = [[(1497, 98), (1497, 88), (1690, 0), (1745, 0), (1513, 102), (1513, 1138), (1497, 1138)], [(1462, 692), (1467, 692), (1467, 1136), (1462, 1136)], [(1577, 672), (1800, 683.5), (1800, 687), (1577, 676)]]


def patio2(res, to_lab, rng):
    """Photo 06, second list of the user: pot shadow (L) and blue shine off the green table, purple off the bricks, one cream on the sofa, blue light off the leaves, door gap neutral."""
    h, w = res.shape[:2]
    k = w / W
    lab = to_lab(cv2.resize(res, (W, H), interpolation=cv2.INTER_AREA))
    L, a, b = cv2.split(lab)
    up = lambda q: cv2.resize(q.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    pots = np.maximum(outline(TEAL6), outline(POT6))
    leafy = smooth(np.hypot(a, b), 15, 20) * smooth(-a, 6, 10)
    leafy[895:] = 0      # below it only the olive pot shadow has such a colour
    slit = np.zeros((H, W), np.uint8)
    for q in ([(614, 872), (639, 897)], [(641, 900), (671, 931)]):
        cv2.line(slit, *q, 1, 5)
    table = outline(TABLE6) * (1 - pots) * (1 - cv2.GaussianBlur(np.maximum(leafy, slit), (0, 0), 0.5))
    # table shadow: brightness without the dark joints, against a smooth plane through the lit part
    top = outline(TOP6) * (1 - pots) * (1 - leafy)
    on = top > 0.95
    near = cv2.distanceTransformWithLabels((~on).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)[1]
    first = np.zeros(near.max() + 1, np.float32)
    first[near[on]] = L[on]
    body = cv2.GaussianBlur(cv2.morphologyEx(first[near], cv2.MORPH_CLOSE, np.ones((5, 3))), (0, 0), 1.5)
    y, x = np.mgrid[:H, :W].astype(np.float32)
    x, y = (x - 300) / 300, (y - 960) / 100
    terms = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)
    use = on.copy()
    for _ in range(12):
        fit = terms @ np.linalg.lstsq(terms[use], body[use], rcond=None)[0]
        use = on & (body > fit - 1.5)
    lift = top * np.minimum(0.85 * np.maximum(fit - body, 0), 24)
    # bricks: purple ones to brick red, blue joints to grey, pink a little calmer
    soft = [cv2.GaussianBlur(q, (0, 0), 1.2) for q in (a, b)]
    wall = np.maximum(*(outline(q) for q in WALLS6)) * (1 - smooth(-soft[0], 1.5, 4)) * (1 - smooth(soft[0], 24, 30)) * (1 - smooth(soft[1], 16, 22))
    db = 0.75 * wall * np.maximum(2 + 6 * smooth(soft[0], 4, 11) - soft[1], 0)
    da = -0.35 * wall * np.maximum(soft[0] - 12, 0)
    # sofa: one cream
    own = np.maximum.reduce([smooth(b, 18, 23), smooth(-b, 5, 9), smooth(a, 8, 12), smooth(-a, 4, 7), 1 - smooth(L, 34, 44)])
    sofa = outline(SOFA6) * (1 - own)
    sure = (sofa > 0.8).astype(np.float32)
    for goal, c, d in ((0.8, a, da), (6.5, b, db)):
        d += 0.8 * cv2.GaussianBlur(sofa, (0, 0), 0.5) * np.where(sofa > 0, goal - blur_inside(c, sure, 2.5), 0)
    spots = 0.9 * np.maximum.reduce([outline(q) for q in DOOR6])
    leaves = np.maximum.reduce([outline(q) for q in LEAVES6]) * (1 - outline(POT6)) * (1 - outline(TABLE6) * (1 - leafy))
    print(f"  table lift up to {lift.max():.1f}, sofa b {np.percentile(b[sure > 0], 5):.1f}..{np.percentile(b[sure > 0], 95):.1f}")
    lift, table, da, db, spots, leaves, teal = (up(q) for q in (lift, table, da, db, spots, leaves, outline(TEAL6)))
    seen = np.zeros((h, w), bool)
    for y0 in range(0, h, 512):
        s = slice(y0, y0 + 512)
        new = to_lab(res[s])
        A, B = new[..., 1], new[..., 2]
        leaf = leaves[s] * smooth(-A, 1.5, 5) * (1 - teal[s] * (1 - smooth(B, 10, 18)))
        glint = leaves[s] * smooth(-B, 1, 4) * (1 - smooth(A, 1, 3)) * (1 - teal[s])      # window blue on shiny leaves
        leaf = np.maximum(leaf, glint)
        on = (lift[s] > 0.02) | (table[s] > 0.01) | (np.abs(da[s]) + np.abs(db[s]) > 0.02) | (spots[s] > 0.01) | (leaf > 0.01)
        seen[s] = on
        if not on.any():
            continue
        A, B = A + da[s], B + db[s]
        B = B + leaf * (1 - teal[s]) * 0.8 * np.maximum(0.75 * np.abs(A) + 1 - B, 0)
        c = np.hypot(A, B)
        cut = (1 - leaf * np.clip(0.35 * (1 - 26 / np.maximum(c, 1e-3)), 0, 1)) * (1 - spots[s])
        A, B = A * cut, B * cut
        t = 0.8 * table[s]
        L0 = new[..., 0] + lift[s]
        new = np.dstack([L0, A + t * (-6.5 - A), B + t * (4.5 - B)]).astype(np.float32)
        for _ in range(3):
            rgb = np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1)
            new[..., 0] += L0 - cv2.cvtColor(rgb, cv2.COLOR_BGR2LAB)[..., 0]
        out = np.clip(np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1) * 255 + rng.random(new.shape, dtype=np.float32), 0, 255).astype(np.uint8)
        res[s] = np.where(on[..., None], out, res[s])
    return seen


UNDER6 = [[(480.5, 830.5), (500, 828), (540, 823), (580, 817.5), (620, 812.5), (632.5, 811.5), (631.8, 848.5), (625, 845.5), (605, 843.5), (575, 845.5), (549, 850), (540, 843), (530, 841), (509, 841), (480.5, 843)],
          [(639, 810.5), (650, 817.5), (660, 825), (680, 840.5), (700, 854.5), (720, 869.5), (738.5, 884), (734.5, 888), (730.5, 895), (728.5, 903), (727.8, 930), (707.5, 930), (706.5, 914), (700, 906.5), (680, 888), (660, 871), (638.5, 851)],
          [(738, 925), (737.5, 905), (739, 898), (743, 891.5), (749, 888.5), (760, 886.5), (780, 882.5), (800, 879), (820, 875), (840, 870.5), (858, 865.5), (880, 863), (904, 863), (904.5, 940), (780, 940)]]


def under6(res, to_lab, rng):
    """Photo 06: the user wants the black shadow under the sofa lighter (not gone) and its brown tint out."""
    h, w = res.shape[:2]
    k = w / W
    x0, y0, x1, y1 = 470, 800, 920, 950
    box = np.s_[round(y0 * k):round(y1 * k), round(x0 * k):round(x1 * k)]
    lab = to_lab(cv2.resize(res, (W, H), interpolation=cv2.INTER_AREA))[y0:y1, x0:x1]
    L, a, b = cv2.split(lab)
    area = np.maximum.reduce([outline(q) for q in UNDER6])[y0:y1, x0:x1]
    size = (box[1].stop - box[1].start, box[0].stop - box[0].start)
    up = lambda q: cv2.resize(q.astype(np.float32), size, interpolation=cv2.INTER_LINEAR)
    things = lambda L, a, b: np.maximum.reduce([smooth(-a, 4, 7) * smooth(b, 4, 8) * smooth(L, 14, 24), smooth(a, 10, 18) * smooth(b, 5, 11) * smooth(L, 13, 20), smooth(L, 48, 60)])   # leaves, red frame, table edge
    sure = (area * (1 - cv2.dilate(things(L, a, b).astype(np.float32), np.ones((3, 3)))) > 0.9).astype(np.float32)
    inner = up(cv2.GaussianBlur(cv2.erode(sure, np.ones((3, 3))), (0, 0), 1))
    area = cv2.GaussianBlur(cv2.dilate(area.astype(np.float32), np.ones((3, 3))), (0, 0), 0.8)      # up to the frame itself; its colour stops the change there
    low = [up(blur_inside(c, sure, 5)) for c in (L, a, b)]
    new = to_lab(res[box])
    area = up(area) * (1 - cv2.GaussianBlur(things(*cv2.split(cv2.GaussianBlur(new, (0, 0), 1.2))).astype(np.float32), (0, 0), 1))
    lift = 12 * area * (1 - smooth(low[0], 12, 42))
    tint = 0.9 * area * (1 - smooth(low[0], 16, 34))
    L0 = new[..., 0] + lift + 0.5 * inner * lift / np.maximum(low[0], 8) * (new[..., 0] - low[0]).clip(-10, 10)
    A, B = new[..., 1] - tint * low[1], new[..., 2] - tint * low[2]
    dark = cv2.GaussianBlur(new[..., 0], (0, 0), 4)
    calm = 1 - 0.75 * area * (1 - smooth(dark, 18, 32)) * smooth(cv2.GaussianBlur(B, (0, 0), 3), 1, 4)      # red-brown glow in the dark
    new = np.dstack([L0, A * calm, B * calm]).astype(np.float32)
    for _ in range(3):
        rgb = np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1)
        new[..., 0] += L0 - cv2.cvtColor(rgb, cv2.COLOR_BGR2LAB)[..., 0]
    out = np.clip(np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1) * 255 + rng.random(new.shape, dtype=np.float32), 0, 255).astype(np.uint8)
    on = (lift > 0.02) | (tint > 0.01) | (calm < 0.99)
    res[box] = np.where(on[..., None], out, res[box])
    seen = np.zeros((h, w), bool)
    seen[box] = on
    print(f"  under the sofa: lift up to {lift.max():.1f}")
    return seen


def lighter_ceiling(res, to_lab, rng, gain=1.07):
    """Photo 06: the user wants the underside of the overhang 5-8% lighter. One factor on L, so its own shading stays."""
    h, w = res.shape[:2]
    y1 = round(402 * w / W)
    part = cv2.resize(outline(CEILING6).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)[:y1]
    new = to_lab(res[:y1])
    new[..., 0] *= 1 + (gain - 1) * part
    out = np.clip(np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1) * 255 + rng.random(new.shape, dtype=np.float32), 0, 255).astype(np.uint8)
    seen = np.zeros((h, w), bool)
    seen[:y1] = part > 0.004
    res[:y1] = np.where(seen[:y1, :, None], out, res[:y1])
    return seen


LAMP7 = [(1241, 363), (1250, 361), (1300, 350), (1350, 339.5), (1400, 328.5), (1427, 322), (1430, 326), (1451, 349), (1471, 365), (1468, 368), (1430, 376.5), (1400, 382.5), (1360, 390.5), (1353, 392.5), (1303, 398.5), (1242, 365)]


def kitchen(res, to_lab, rng):
    """Photo 07: rims the coarse masks leave on the white surfaces and on the blue lit floor. a/b only; painted walls, panel and curtain stay."""
    h, w = res.shape[:2]
    k = w / W
    seen = np.zeros((h, w), bool)
    stool = stools((w, h))
    boxes = {"top": (735, 630, 990, 664), "island": (1058, 660, 1340, 1170), "feet": (1378, 700, 1684, 850), "lamp": (1220, 290, 1490, 404), "red": (110, 960, 1060, 1200)}
    for n, (x0, y0, x1, y1) in boxes.items():
        s = np.s_[round(y0 * k):round(y1 * k), round(x0 * k):round(x1 * k)]
        size = (s[1].stop - s[1].start, s[0].stop - s[0].start)
        area = lambda *q: cv2.resize(np.maximum.reduce([outline(p) for p in q])[y0:y1, x0:x1].astype(np.float32), size, interpolation=cv2.INTER_LINEAR)
        lab = to_lab(res[s])
        L, a, b = (cv2.GaussianBlur(c, (0, 0), 1.2) for c in cv2.split(lab))
        blue = smooth(-b, 1, 3.5)
        free = 1 - stool[s]
        if n == "top":                                        # worktop
            m = 0.9 * blue * area([(735, 641), (990, 643), (988, 652), (895, 659), (893, 661), (735, 649)])
        elif n == "island":                                   # white panel between the stools; blue rims on the floor around them
            m = np.maximum(0.9 * area([(1063, 703), (1110, 698), (1224, 681), (1224, 929), (1064, 1011)]) * free,
                           0.9 * blue * free * area([(1063, 1014), (1226, 931), (1336, 962), (1340, 962), (1340, 1170), (1063, 1170)]))
        elif n == "feet":                                     # blue floor between and beside the thin legs
            m = 0.9 * blue * area([(1378, 716), (1440, 716), (1440, 731), (1520, 731), (1603, 742), (1603, 822), (1684, 834), (1684, 850), (1378, 850)])
            rest = area([(735, 641), (925, 641), (925, 654), (895, 659), (893, 661), (735, 649)]) * (1 - area([(766, 636), (800, 636), (800, 647), (766, 647)], [(806, 636), (850, 636), (846, 643), (810, 643)]))
            m = np.maximum(m, 0.9 * rest * smooth(b, 0.8, 2.5))      # last warm light of the wall lamp
        elif n == "red":                                      # two faint red patches on the dark floor, down to the floor around them
            floor = area([(110, 1200), (155, 988), (240, 965), (700, 965), (890, 1070), (1040, 1157), (1050, 1200)])
            low = [cv2.resize(cv2.GaussianBlur(cv2.resize(q, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA), (0, 0), 5), size, interpolation=cv2.INTER_LINEAR) for q in (a, b)]
            much = floor * smooth(low[0], 1.8, 3.5)
            m = np.zeros_like(b)
        else:                                                 # ceiling right beside the lamp: its yellow and orange light
            m = 0.95 * area([(1220, 290), (1490, 290), (1490, 398), (1220, 398)]) * (1 - area(LAMP7))
        m = m.astype(np.float32)
        L0 = lab[..., 0].copy()
        warm = np.zeros_like(m)
        if n == "island":                                     # shadow of the right stool foot: the light around it was blue, the shadow not
            warm = cv2.GaussianBlur(0.9 * free * smooth(b, 4.5, 7) * area([(1262, 948), (1330, 964), (1337, 1011), (1340, 1100), (1262, 1100)]), (0, 0), 1)
        if n == "red":
            lab[..., 1] -= much * np.maximum(low[0] - 1.5, 0)
            lab[..., 2] -= much * np.maximum(low[1] - 4.3, 0)
            warm = np.zeros_like(m)
        new = np.dstack([L0, lab[..., 1] * (1 - m) + warm * (1.1 - a), lab[..., 2] * (1 - m) + warm * (3.4 - b)]).astype(np.float32)
        for _ in range(3):
            rgb = np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1)
            new[..., 0] += L0 - cv2.cvtColor(rgb, cv2.COLOR_BGR2LAB)[..., 0]
        out = np.clip(np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1) * 255 + rng.random(new.shape, dtype=np.float32), 0, 255).astype(np.uint8)
        on = (m > 0.03) | (warm > 0.03)
        if n == "red":
            on = much > 0.02
        res[s] = np.where(on[..., None], out, res[s])
        seen[s] |= on
    return seen


def kitchen2(res, to_lab, rng):
    """Photo 07, list of the user: lamp light on the panel, ceiling lamp, candle glow on the mint wall, curtain, stools, red mirror image
    on the left worktop, yellow shelves in the wine cabinet. a/b only; L changes in one place, the window shine on the floor."""
    h, w = res.shape[:2]
    k = w / W
    seen = np.zeros((h, w), bool)
    stool = stools((w, h))
    boxes = {"niche": (728, 352, 906, 648), "metal": (980, 480, 1040, 662), "lamp": (1230, 310, 1482, 406), "wall": (1676, 116, 1800, 1016), "curtain": (1276, 396, 1364, 704),
             "stools": (1056, 626, 1344, 1170), "red": (0, 575, 80, 785), "wine": (440, 488, 736, 900), "shine": (896, 700, 1800, 1200)}
    for n, (x0, y0, x1, y1) in boxes.items():
        s = np.s_[round(y0 * k):round(y1 * k), round(x0 * k):round(x1 * k)]
        hh, ww = s[0].stop - s[0].start, s[1].stop - s[1].start

        def area(*qs, soft=1.2):                              # polygons at full size
            m = np.zeros((hh, ww), np.uint8)
            for q in qs:
                cv2.fillPoly(m, [np.round((np.array(q) * k - (s[1].start, s[0].start)) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
            return cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), soft)
        box = lambda a, b, c, d: [(a, b), (c, b), (c, d), (a, d)]
        down = lambda q: cv2.resize(q.astype(np.float32), (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
        up = lambda q: cv2.resize(q.astype(np.float32), (ww, hh), interpolation=cv2.INTER_LINEAR)
        lab = to_lab(res[s])
        L, a, b = (cv2.GaussianBlur(c, (0, 0), 1.5) for c in cv2.split(lab))
        c = np.hypot(a, b)
        new = lab.copy()

        def even(m, goal, sigma):                             # wide light off, every pixel keeps its own difference
            inside = (down(m) > 0.9).astype(np.float32)
            for i in (0, 1):
                new[..., i + 1] += m * (goal[i] - up(blur_inside(down(lab[..., i + 1]), inside, sigma)))

        def scale(m, fa, fb):
            new[..., 1] *= 1 - m * (1 - fa); new[..., 2] *= 1 - m * (1 - fb)
        if n == "niche":
            block, bowl, plug = area([(765, 572), (799, 562), (799, 645), (770, 645), (765, 610)]), area(box(806, 606, 852, 646)), area([(753, 589.5), (767, 589.5), (767, 610), (753, 610)])
            m = area([(735.3, 361.2), (896.8, 393.2), (897.3, 638.6), (735.3, 638.8)]) * (1 - np.maximum.reduce([block * smooth(np.abs(c - 19), 7, 12), plug, bowl * smooth(a, 8, 13)]))
            own = np.maximum.reduce([1 - smooth(L, 42, 54), smooth(c, 36, 44) * area(box(850, 520, 906, 640)), smooth(-b, 2, 6), smooth(L, 86, 92), smooth(-a, 7, 11)])
            m = m * (1 - own)
            even(m, (0.8, 8.5), 2.5)
            scale(plug, 0.1, 0.1)
            scale(area(box(735, 440, 850, 640)) * (1 - np.maximum(block, bowl)) * (1 - smooth(L, 34, 48)), 0.2, 0.2)      # black lamp and cord
            scale(area(box(815, 455, 852, 498), soft=12) * (1 - m), 0.35, 0.35)      # lamp head and its bulb
            scale(np.maximum(block, bowl) * (1 - m), 0.7, 0.7)
        elif n == "metal":                                    # lamp light on the picture frame and the coffee maker
            m = np.maximum(area(box(1024, 482, 1038, 530), soft=8) * smooth(a, 5, 10), area([(988, 610), (1013, 609), (1013, 650), (986, 652)]) * smooth(c, 3, 6))
            scale(m, 0.3, 0.45)
        elif n == "lamp":                                     # orange paper shade to a calm cream; the ceiling around it is neutral already
            m = area([(1232, 361), (1250, 355), (1350, 332), (1427, 315), (1436, 322), (1455, 344), (1478, 365), (1470, 373), (1430, 382), (1400, 388), (1360, 396), (1303, 403), (1236, 368)], soft=3)
            new[..., 1] += m * (lab[..., 1] * 0.12 - lab[..., 1])
            new[..., 2] += m * (9 * np.tanh(lab[..., 2] * 0.3 / 9) - lab[..., 2])
        elif n == "wall":
            things = np.maximum.reduce([area(q) for q in KEEP["07"][3:5]])
            flame = np.maximum(area(box(1744, 480, 1754, 493)), area(box(1791, 472, 1800, 486)))
            m = area([(1682.4, 157.5), (1740, 138), (1802, 121), (1802, 612), (1699, 612), (1697, 700), (1695, 770), (1696, 1008), (1682.6, 1008)]) * (1 - things) * smooth(L, 50, 58) * (1 - smooth(L, 88, 94) * flame)
            even(m, (-4.6, -1.8), 2)
            scale(flame * (1 - m), 0.5, 0.5)
        elif n == "curtain":
            m = area([(1279, 412), (1359, 402), (1359, 698), (1279, 698)]) * (1 - np.maximum(smooth(-a, 6, 10) * smooth(b, 6, 11), smooth(a, 7, 11))) * (1 - stool[s]) * (1 - area(box(1270, 644.5, 1336.8, 706)))      # not the bar in front
            scale(m, 0.08, 0.08)
        elif n == "stools":
            scale(np.clip(stool[s] * 1.3, 0, 1), 0.06, 0.06)
        elif n == "red":
            m = np.maximum(area([(0, 718), (70, 718), (68, 727), (42, 751), (0, 781)], soft=2), area(box(0, 580, 46, 684)) * smooth(a + b, 1, 4))
            scale(m, 0.05, 0.05)
        elif n == "wine":                                     # shelves stay wood, only calmer
            scale(area([(446, 494), (589, 505), (589, 868), (446, 896)]), 0.4, 0.4)
            scale(area([(609, 533), (731, 537), (731, 666), (609, 672)]), 0.15, 0.15)
        else:                                                 # shine of the window: the bright, blurred part of L goes down, grain stays
            feet = area([(1386, 722), (1389, 720), (1433, 719), (1434.5, 726), (1387, 727.5)], [(1456.5, 741), (1459, 735.5), (1508, 734), (1509.8, 741), (1457, 743)])      # white feet of the red chair
            floor = area([(1060, 1157), (1062, 1013), (1226, 930), (1337, 960), (1338, 758), (1364, 750), (1364, 713), (1380, 717), (1520, 728), (1603, 735), (1603, 825), (1683, 837), (1683, 1008), (1697, 1010), (1697, 1055), (1800, 1090), (1800, 1200), (1060, 1200)])
            floor *= (1 - stool[s]) * (1 - feet) * (1 - smooth(c, 20, 28))
            inside = ((down(floor) > 0.9) & (down(L) > 26)).astype(np.float32)
            low = up(blur_inside(down(lab[..., 0]), inside, 6))
            new[..., 0] -= floor * 0.45 * np.maximum(low - 52, 0) * smooth(low, 50, 62) * smooth(L, 38, 52)
        L0 = new[..., 0].copy()
        for _ in range(3):
            rgb = np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1)
            new[..., 0] += L0 - cv2.cvtColor(rgb, cv2.COLOR_BGR2LAB)[..., 0]
        out = np.clip(np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1) * 255 + rng.random(new.shape, dtype=np.float32), 0, 255).astype(np.uint8)
        on = (np.abs(new[..., 1:] - lab[..., 1:]).max(2) > 0.15) | (np.abs(L0 - lab[..., 0]) > 0.05)
        res[s] = np.where(on[..., None], out, res[s])
        seen[s] |= on
    return seen


def kitchen3(res, to_lab, rng):
    """Photo 07, next list: white light spots on the cabinet and the glow on the ceiling above the lamp go (L, with the grain of the same surface
    beside them); last blue and pink rims, too much blue low on the left mint wall and on the navy wall (a/b only)."""
    h, w = res.shape[:2]
    k = w / W
    seen = np.zeros((h, w), bool)
    boxes = {"spot1": (318, 545, 388.6, 645), "spot2": (535, 395, 592, 450), "glow": (1130, 200, 1560, 376), "strip": (1236, 316, 1476, 406),
             "rims": (1334, 380, 1612, 1012), "navy": (1600, 340, 1686, 835), "mint": (0, 200, 176, 670)}
    for n, (x0, y0, x1, y1) in boxes.items():
        s = np.s_[round(y0 * k):round(y1 * k), round(x0 * k):round(x1 * k)]
        hh, ww = s[0].stop - s[0].start, s[1].stop - s[1].start

        def area(q, soft=1.2):
            m = np.zeros((hh, ww), np.uint8)
            cv2.fillPoly(m, [np.round((np.array(q) * k - (s[1].start, s[0].start)) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
            return cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), soft)
        box = lambda a, b, c, d: [(a, b), (c, b), (c, d), (a, d)]
        lab = to_lab(res[s])
        L, a, b = (cv2.GaussianBlur(c, (0, 0), 1.5) for c in cv2.split(lab))
        new = lab.copy()
        if n in ("spot1", "spot2", "glow"):
            if n == "glow":
                shape = [(1427, 323), (1377, 334.4), (1327, 345.4), (1285, 354), (1242, 362.4), (1222, 366), (1222, 335), (1255, 298), (1345, 276), (1445, 276), (1480, 300), (1492, 335), (1480, 366), (1470.5, 363.5), (1452, 349)]
                lamp = area([(1236, 364), (1428, 320), (1474, 365), (1440, 377), (1236, 377)])
                hard, soft, sigma, move = area(shape), area(shape, 7 * k), 22, -66
                clean = (hard < 0.02) & (lamp < 0.02)
                top = area([(1130, 200), (1560, 200), (1560, 377), (1470.5, 363.8), (1452, 349.3), (1427, 323.3), (1377, 334.7), (1327, 345.7), (1285, 354.3), (1242, 362.7), (1130, 377)], 1)      # never over the lamp itself
                m = np.clip(cv2.GaussianBlur(cv2.dilate(hard, np.ones((41, 41))), (0, 0), 4 * k), 0, 1) * top
            else:
                c, r, move = ((367, 585.5), (22.5, 17.5), 34) if n == "spot1" else ((574, 418), (11, 9.5), 19)
                yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
                d = np.hypot(((xx + s[1].start) / k - c[0]) / r[0], ((yy + s[0].start) / k - c[1]) / r[1])
                m = 1 - smooth(d, 0.88, 1.0)
                clean, sigma = d > 1.0, 7
            q = lambda z: cv2.resize(z.astype(np.float32), None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA)
            weight = cv2.GaussianBlur(q(clean), (0, 0), sigma) + 1e-6
            fill = [cv2.resize(cv2.GaussianBlur(q(lab[..., i] * clean), (0, 0), sigma) / weight, (ww, hh), interpolation=cv2.INTER_CUBIC) for i in range(3)]
            t = slice(s[0].start + round(move * k), s[0].stop + round(move * k))
            near = to_lab(res[t, s[1]])                       # grain of the same surface, beside the spot
            grain = near - cv2.GaussianBlur(near, (0, 0), 6)
            grain = np.clip(grain, -2.5, 2.5)
            for i in range(3):
                new[..., i] = lab[..., i] * (1 - m) + m * (fill[i] + grain[..., i])
        elif n == "strip":                                    # lit gap of the lamp: less glaring
            m = area([(1240, 362.5), (1427, 321.5), (1473, 365), (1400, 388), (1303, 401), (1240, 368)])
            new[..., 0] -= m * 0.6 * np.maximum(lab[..., 0] - 86, 0)
        elif n == "rims":
            m = area(box(1335.5, 700, 1344, 1010)) * smooth(-b, 0.5, 2.5)
            m = np.maximum(m, area(box(1358, 698, 1371, 754)) * smooth(-np.minimum(a, b), 0.3, 1.5))
            m = np.maximum(m, area(box(1597, 385, 1608, 436)) * smooth(a, 4, 8) * smooth(8 - b, 0, 4))
            new[..., 1:] *= 1 - 0.9 * m[..., None]
        else:
            if n == "navy":
                m = area([(1603.8, 361), (1681.5, 348), (1681.5, 829), (1605, 823)]) * smooth(L, 20, 26) * (1 - smooth(L, 52, 58)) * smooth(-b, 4, 8) * (1 - smooth(a, 7, 10))
                goal = (None, -14.5)
            else:
                m = area([(0, 203), (173, 240), (173, 661), (52, 665), (0, 665)]) * smooth(np.hypot(a, b), 10, 14) * smooth(L, 55, 62)
                goal = (-12.4, -11.2)
            down = lambda z: cv2.resize(z.astype(np.float32), (round(ww / k), round(hh / k)), interpolation=cv2.INTER_AREA)
            inside = (down(m) > 0.9).astype(np.float32)
            for i in (0, 1):
                if goal[i] is not None:
                    low = cv2.resize(blur_inside(down(lab[..., i + 1]), inside, 3), (ww, hh), interpolation=cv2.INTER_LINEAR)
                    new[..., i + 1] += m * np.maximum(goal[i] - low, 0)
        new = new.astype(np.float32)
        L0 = new[..., 0].copy()
        for _ in range(3):
            rgb = np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1)
            new[..., 0] += L0 - cv2.cvtColor(rgb, cv2.COLOR_BGR2LAB)[..., 0]
        out = np.clip(np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1) * 255 + rng.random(new.shape, dtype=np.float32), 0, 255).astype(np.uint8)
        on = (np.abs(new[..., 1:] - lab[..., 1:]).max(2) > 0.15) | (np.abs(L0 - lab[..., 0]) > 0.1)
        res[s] = np.where(on[..., None], out, res[s])
        seen[s] |= on
    return seen


def lamp_glow(res, to_lab, rng, share=0.35):
    """Photo 07: a small warm glow on the ceiling right around the paper lamp, so it looks lit; share of the original glow (a 10, b 24, L +13)."""
    h, w = res.shape[:2]
    k = w / W
    x0, y0, x1, y1 = 1130, 230, 1600, 440
    s = np.s_[round(y0 * k):round(y1 * k), round(x0 * k):round(x1 * k)]
    hh, ww = s[0].stop - s[0].start, s[1].stop - s[1].start

    def area(q, soft=1.2):
        m = np.zeros((hh, ww), np.uint8)
        cv2.fillPoly(m, [np.round((np.array(q) * k - (s[1].start, s[0].start)) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
        return cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), soft)
    lamp = area([(1242, 362.7), (1285, 354.3), (1327, 345.7), (1377, 334.7), (1427, 323.3), (1452, 349.3), (1470.5, 363.8), (1468, 368), (1430, 376.5), (1400, 382.5), (1360, 390.5), (1353, 392.5), (1303, 398.5)])
    ceiling = area([(1130, 230), (1600, 230), (1600, 388), (1360, 422), (1280, 416), (1130, 369)])
    far = cv2.distanceTransform((lamp < 0.5).astype(np.uint8), cv2.DIST_L2, 5) / k
    yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
    x, y = (xx + s[1].start) / k, (yy + s[0].start) / k
    round_ = np.exp(-0.5 * (((x - 1362) / 75) ** 2 + ((y - 345) / 48) ** 2))      # soft and round, strongest at the middle of the lamp
    g = np.exp(-0.5 * (far / 24) ** 2) * np.minimum(round_ * 1.45, 1) * (1 - 0.5 * smooth(y - (362.7 - 0.02 * (x - 1242)), 0, 25))
    g = cv2.GaussianBlur(g, (0, 0), 4 * k) * (1 - lamp) * ceiling * share
    lab = to_lab(res[s])
    new = (lab + g[..., None] * np.array((13, 8, 24), np.float32)).astype(np.float32)
    L0 = new[..., 0].copy()
    for _ in range(3):
        rgb = np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1)
        new[..., 0] += L0 - cv2.cvtColor(rgb, cv2.COLOR_BGR2LAB)[..., 0]
    out = np.clip(np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1) * 255 + rng.random(new.shape, dtype=np.float32), 0, 255).astype(np.uint8)
    on = g > 0.002
    res[s] = np.where(on[..., None], out, res[s])
    seen = np.zeros((h, w), bool)
    seen[s] = on
    return seen


def kitchen5(res, to_lab, rng):
    """Photo 07, next list: the see-through figure beside the brown chair goes; candle light on the wall and the pale patch on the navy wall at the
    window; black patches low on the bar and dark floor corners; picture frame, worktops, chairs, one red for the red armchair."""
    h, w = res.shape[:2]
    k = w / W
    seen = np.zeros((h, w), bool)
    stool = stools((w, h))
    boxes = {"figure": (1470, 690, 1604, 812), "patch": (1603, 350, 1682, 475), "candle": (1682, 340, 1800, 614), "bar": (892, 650, 1130, 1165), "side": (1220, 640, 1340, 966), "gap": (1218, 655, 1240, 684), "edge": (1674, 830, 1704, 1012),
             "floor": (105, 840, 1070, 1200), "corner": (1690, 1050, 1800, 1200), "frame": (906, 432, 1042, 610), "slab": (733, 636, 992, 662), "chair": (1552, 646, 1604, 750), "red": (1374, 655, 1516, 746)}
    for n, (x0, y0, x1, y1) in boxes.items():
        s = np.s_[round(y0 * k):round(y1 * k), round(x0 * k):round(x1 * k)]
        hh, ww = s[0].stop - s[0].start, s[1].stop - s[1].start

        def area(q, soft=1.2):
            m = np.zeros((hh, ww), np.uint8)
            cv2.fillPoly(m, [np.round((np.array(q) * k - (s[1].start, s[0].start)) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
            return cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), soft)
        down = lambda z: cv2.resize(z.astype(np.float32), (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
        up = lambda z: cv2.resize(z.astype(np.float32), (ww, hh), interpolation=cv2.INTER_LINEAR)
        lab = to_lab(res[s])
        L, a, b = (cv2.GaussianBlur(c, (0, 0), 1.5) for c in cv2.split(lab))
        c = np.hypot(a, b)
        new = lab.copy()
        low = lambda i, m, sigma: up(blur_inside(down(lab[..., i]), (down(m) > 0.85).astype(np.float32), sigma))

        def fill(clean, sigma, shift):                        # surface from its clean surroundings, with grain from (dx, dy) beside it
            weight = cv2.GaussianBlur(down(clean), (0, 0), sigma) + 1e-6
            base = np.dstack([up(cv2.GaussianBlur(down(lab[..., i] * clean), (0, 0), sigma) / weight) for i in range(3)])
            dx, dy = round(shift[0] * k), round(shift[1] * k)
            near = to_lab(res[s[0].start + dy:s[0].stop + dy, s[1].start + dx:s[1].stop + dx])
            return base + np.clip(near - cv2.GaussianBlur(near, (0, 0), 6), -4, 4)
        if n == "figure":
            yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
            floor = np.maximum(area([(1470, 746), (1513, 735), (1546, 738), (1546, 812), (1470, 812)]), area([(1575, 749), (1579, 749), (1576.5, 775), (1575, 812), (1546, 812), (1546, 804), (1570, 803), (1577, 790)]))
            left = [(1531, 731.5), (1554.3, 733.8), (1553.8, 783), (1551, 792), (1546, 803), (1518, 796), (1515, 786), (1518, 776), (1539, 774), (1544, 770), (1524, 760), (1524.5, 751)]
            right = [(1572.3, 746), (1574.2, 750), (1573.5, 774), (1576.5, 785), (1575, 793), (1571.5, 801), (1565, 801), (1562.6, 786), (1566, 768)]
            things = area([(1554.6, 733), (1573, 741), (1571.5, 747), (1562.3, 786), (1561, 803), (1555, 803), (1553.6, 784)], 2)      # table leg and its shadow
            legs = area([(1579, 742), (1604, 742), (1604, 812), (1590, 812), (1584, 806), (1570, 809), (1571, 799)], 2)
            hole = np.maximum(area(left, 3), area(right, 2))
            clean = floor * (cv2.dilate(hole, np.ones((9, 9))) < 0.03) * (things < 0.03) * (legs < 0.03)
            new = new * (1 - hole[..., None] * (1 - things[..., None])) + fill(clean.astype(np.float32), 7, (-52, 8)) * (hole * (1 - things))[..., None]
            for dest, dx, gain in (([(1539.3, 700), (1557.2, 700), (1556.2, 716.6), (1539, 715.2)], 17.6, 1), ([(1559.3, 700), (1564.4, 700), (1565.2, 717.2), (1558.4, 716.7)], 39.5, 1),
                                   ([(1535.8, 714.8), (1556.2, 716.5), (1555.2, 739), (1531.4, 737)], 19, 0.97), ([(1558.4, 716.7), (1565.2, 717.2), (1564.3, 732.5), (1557.8, 733.9)], 41, 0.88)):
                m = (area(dest, 1.5) if dx > 30 or dx < 18 else area(dest, 5) * area([(1520, 714.2), (1556.2, 716.4), (1555.1, 745), (1520, 745)], 1.5))[..., None]                # glass, sill and wood rail from their clean part further left, along their slope
                moved = cv2.remap(lab, xx - dx * k, yy - 0.07 * dx * k, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                new = new * (1 - m) + m * moved * np.array((gain, 1, 1), np.float32)
            m = area([(1553, 676), (1560, 676), (1558.8, 733), (1564, 731.5), (1572.5, 742), (1562.5, 786), (1553.5, 786)]) * (1 - smooth(a, 8, 12))      # steel leg: green and blue rims
            new[..., 1:] *= 1 - 0.8 * m[..., None]
        elif n == "patch":
            m = area([(1603.9, 384), (1628, 380), (1634, 405), (1628, 432), (1603.9, 424)], 3 * k) * area([(1603.9, 340), (1690, 340), (1690, 480), (1603.9, 480)])
            m = np.clip(m * 2.2, 0, 1)
            clean = area([(1604.5, 362), (1681, 349), (1681, 460), (1604.5, 460)]) * (m < 0.02)
            new = lab * (1 - m[..., None]) + m[..., None] * fill(clean, 14, (32, 0))
        elif n == "candle":
            things = np.maximum.reduce([area(q, 4) for q in KEEP["07"][3:5]])
            m = area([(1683, 340), (1802, 340), (1802, 612), (1683, 612)]) * (1 - things) * smooth(-a, 1.5, 3)
            glow = np.maximum(low(0, m, 3) - 72.3, 0)
            yy = (np.mgrid[0:hh, 0:ww][0] + s[0].start) / k
            new[..., 0] -= m * 0.9 * glow * (1 - smooth(yy, 520, 590))
        elif n == "bar":
            front, end = area([(897.5, 684), (1043, 698), (1061, 693), (1061.4, 1147), (1046, 1157), (897.5, 1057)]), area([(896, 659.5), (1043, 672), (1043, 697.5), (896, 683)])
            under = area([(1043.5, 672), (1121, 664), (1117, 684), (1061, 692), (1043.5, 697)]) * (1 - stool[s] * area([(1116.5, 640), (1130, 640), (1130, 700), (1116.5, 700)]))
            sm = [cv2.GaussianBlur(q, (0, 0), 1.2 * k) for q in (lab[..., 0], lab[..., 1], lab[..., 2])]
            for m, ga, gb, lift in ((front, 11, 23, 27), (end, 9, 15, 0), (under, 10, 21, 22)):
                m = m * (1 - smooth(sm[1], ga - 5, ga - 1))
                new[..., 1] += m * (ga - sm[1]); new[..., 2] += m * (gb - sm[2])
                new[..., 0] += m * 0.75 * np.maximum(lift - sm[0], 0)
        elif n == "side":
            m = area([(1226.5, 678), (1336.5, 650), (1336.5, 958), (1226.5, 926)]) * (1 - np.clip(cv2.dilate(stool[s], np.ones((5, 5))) * 1.2, 0, 1))
            sm = [cv2.GaussianBlur(lab[..., i] * m, (0, 0), 1.5 * k) / (cv2.GaussianBlur(m, (0, 0), 1.5 * k) + 1e-3) for i in range(3)]
            new[..., 1] += m * 0.85 * (7 - sm[1]); new[..., 2] += m * 0.85 * (13 - sm[2])
        elif n == "gap":                                      # bar wood between the two stools
            m = area([(1225.5, 667.5), (1234.2, 666), (1234.2, 677.5), (1225.5, 678.5)]) * (1 - smooth(a, 5, 9))
            new[..., 1] += m * (9 - a); new[..., 2] += m * (18 - b); new[..., 0] += m * 0.75 * np.maximum(22 - L, 0)
        elif n == "edge":                                     # yellow and cyan rims of the mint wall beside the piano
            m = area([(1680, 830), (1698.5, 830), (1697, 1009), (1680, 1006)]) * np.maximum(smooth(b, 3, 6), smooth(-b, 3.5, 6)) * smooth(L, 40, 55)
            new[..., 1] += m * (-4.2 - a); new[..., 2] += m * (-1.8 - b)
        elif n in ("floor", "corner"):
            if n == "floor":
                m = area([(157, 985.5), (413, 923), (424, 945.5), (430.5, 944), (604, 901), (609.5, 900), (610, 879), (748, 847), (896, 919.5), (896, 1060), (1045, 1160), (1062, 1200), (110, 1200)], 2)
                dark, share = 34, 0.6
            else:
                m = area([(1716, 1078), (1800, 1110), (1900, 1110), (1900, 1300), (1800, 1300)], 7 * k)
                dark, share = 34, 0.5
            new[..., 0] += m * share * np.maximum(dark - low(0, m, 4), 0) * (1 - 0.6 * smooth(low(0, m, 4) * -1, -16, -8))
            new[..., 1] += m * (1.1 - low(1, m, 4)); new[..., 2] += m * (3.4 - low(2, m, 4))
        elif n == "frame":
            outer, inner = area([(911.3, 461.8), (1034, 438.2), (1036, 605), (912.4, 603.4)]), area([(917, 468.4), (1025.6, 449.8), (1026.8, 595.4), (917, 595)])
            picture = area([(930, 486.5), (1010.3, 475), (1010.3, 569), (930, 572)])
            own = np.maximum.reduce([smooth(-a, 4, 8), smooth(b, 33, 40), smooth(a, 18, 26), smooth(-b, 7, 12), 1 - smooth(L, 26, 36)])
            m = outer * (1 - inner) * (1 - own)
            new[..., 1] += m * (4 - low(1, m, 2)); new[..., 2] += m * (16 - low(2, m, 2))
            new[..., 0] -= m * 0.45 * np.maximum(low(0, m, 2) - 60, 0)
            m = inner * (1 - picture) * (1 - np.maximum(smooth(c, 13, 18), 1 - smooth(L, 56, 64)))
            new[..., 1:] *= 1 - 0.6 * m[..., None]
        elif n == "slab":
            m = area([(735.3, 639), (897, 639), (990, 643), (988, 652), (895, 659), (893, 661), (735.3, 649.5)]) * (1 - smooth(c, 9, 13))
            new[..., 1:] *= 1 - 0.95 * m[..., None]
        elif n == "chair":
            m = area([(1557, 650.5), (1600.8, 655.5), (1600.8, 747), (1572, 741), (1565, 731), (1565.8, 715), (1563.8, 676)])
            new[..., 1] *= 1 - 0.2 * m; new[..., 2] -= m * np.maximum(lab[..., 2] - 1.15 * np.maximum(new[..., 1], 8), 0) + 0 * m
        else:                                                 # red armchair: pink from the window above, orange below; one red
            m = smooth(a, 14, 24) * smooth(L, 8, 16)
            la, lb = low(1, m, 2), low(2, m, 2)
            new[..., 2] += m * 0.9 * (0.5 * la - lb)
            new[..., 1] -= m * 0.6 * np.maximum(la - 48, 0)
        new = new.astype(np.float32)
        L0 = new[..., 0].copy()
        for _ in range(3):
            rgb = np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1)
            new[..., 0] += L0 - cv2.cvtColor(rgb, cv2.COLOR_BGR2LAB)[..., 0]
        out = np.clip(np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1) * 255 + rng.random(new.shape, dtype=np.float32), 0, 255).astype(np.uint8)
        on = (np.abs(new[..., 1:] - lab[..., 1:]).max(2) > 0.2) | (np.abs(L0 - lab[..., 0]) > 0.1)
        res[s] = np.where(on[..., None], out, res[s])
        seen[s] |= on
    return seen


def kitchen6(res, to_lab, rng):
    """Photo 07, last hidden casts, found with the colours boosted four times. a/b only."""
    h, w = res.shape[:2]
    k = w / W
    seen = np.zeros((h, w), bool)
    boxes = {"piano": (1688, 606, 1800, 1100), "door": (1352, 392, 1604, 738), "wall": (1583, 480, 1684, 885), "wine": (440, 488, 596, 900), "top": (176, 180, 740, 330)}
    for n, (x0, y0, x1, y1) in boxes.items():
        s = np.s_[round(y0 * k):round(y1 * k), round(x0 * k):round(x1 * k)]
        hh, ww = s[0].stop - s[0].start, s[1].stop - s[1].start

        def area(q, soft=1.2):
            m = np.zeros((hh, ww), np.uint8)
            cv2.fillPoly(m, [np.round((np.array(q) * k - (s[1].start, s[0].start)) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
            return cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), soft)
        lab = to_lab(res[s])
        L, a, b = (cv2.GaussianBlur(c, (0, 0), 1.5) for c in cv2.split(lab))
        new = lab.copy()
        if n == "piano":                                      # black lacquer: blue window light; the garden mirrored in it only calmer
            m = area([(1699.5, 613), (1802, 613), (1802, 1094), (1716, 1062), (1696.6, 1056), (1696.6, 772), (1699.5, 702)])
            keep = 0.08 + 0.3 * smooth(b, 6, 14)
            new[..., 1:] *= (1 - m * (1 - keep))[..., None]
        elif n == "door":                                     # wood frame: orange parts to the calm brown of the rest; view: less blue
            other = np.maximum.reduce([area([(1352, 690), (1369, 690), (1369, 738), (1352, 738)]), area([(1555, 648), (1604, 648), (1604, 738), (1564, 738)]), area([(1376, 655), (1513, 655), (1513, 738), (1376, 738)])])
            wood = (1 - other) * smooth(a, 3, 6) * smooth(b, 5, 9) * (1 - smooth(a - b, 8, 14)) * (1 - smooth(a, 24, 32))      # not the poppy
            sa, sb = cv2.GaussianBlur(lab[..., 1], (0, 0), 3), cv2.GaussianBlur(lab[..., 2], (0, 0), 3)
            new[..., 1] -= wood * 0.8 * np.maximum(sa - 6, 0); new[..., 2] -= wood * 0.8 * np.maximum(sb - 10, 0)
            blue = (1 - other) * smooth(-b, 2, 5)
            new[..., 1:] *= (1 - 0.7 * blue)[..., None]
        elif n == "wall":                                     # black side table and its floor; blue sky light in the mirror
            table = area([(1583, 688), (1682, 688), (1682, 835), (1583, 850)]) * (1 - smooth(L, 17, 23)) * (1 - smooth(a, 5, 9))
            mirror = area([(1682.5, 486), (1664, 494), (1645, 512), (1631, 540), (1628, 565), (1632, 590), (1640, 606), (1682.5, 606)]) * smooth(-b, 2, 5) * smooth(L, 45, 55)
            floor = area([(1606, 828), (1682, 838), (1682, 885), (1606, 885)], 6)
            new[..., 1:] *= (1 - np.maximum(0.9 * table, 0.7 * mirror))[..., None]
            new[..., 1] += floor * 0.8 * (1.0 - a); new[..., 2] += floor * 0.8 * (3.4 - b)
        elif n == "wine":
            m = area([(446, 494), (589, 505), (589, 868), (446, 896)]) * smooth(-a, 0.2, 1.5)
            new[..., 1:] *= (1 - 0.8 * m)[..., None]
        else:                                                 # yellow line in the shadow above the tall cabinets
            m = area([(180, 182), (737, 316), (737, 325), (180, 191)])
            new[..., 1:] *= (1 - 0.95 * m)[..., None]
        new = new.astype(np.float32)
        L0 = lab[..., 0]
        for _ in range(3):
            rgb = np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1)
            new[..., 0] += L0 - cv2.cvtColor(rgb, cv2.COLOR_BGR2LAB)[..., 0]
        out = np.clip(np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1) * 255 + rng.random(new.shape, dtype=np.float32), 0, 255).astype(np.uint8)
        on = np.abs(new[..., 1:] - lab[..., 1:]).max(2) > 0.2
        res[s] = np.where(on[..., None], out, res[s])
        seen[s] |= on
    return seen


def kitchen7(res, to_lab, rng):
    """Photo 07, last list: black side table with the wall and floor under it, yellow vase, last traces of the removed figure and the streaks on the
    floor, white crumpled thing under the table, candle light on the mint wall. L changes too, always with grain of the same surface."""
    h, w = res.shape[:2]
    k = w / W
    seen = np.zeros((h, w), bool)
    boxes = {"candle": (1682, 400, 1800, 616), "ghost": (1500, 690, 1604, 830), "door": (1500, 636, 1562, 742), "table": (1580, 610, 1684, 900), "streak": (1360, 742, 1440, 1060), "rim": (1690, 606, 1706, 1060)}
    for n, (x0, y0, x1, y1) in boxes.items():
        s = np.s_[round(y0 * k):round(y1 * k), round(x0 * k):round(x1 * k)]
        hh, ww = s[0].stop - s[0].start, s[1].stop - s[1].start

        def area(q, soft=1.2):
            m = np.zeros((hh, ww), np.uint8)
            cv2.fillPoly(m, [np.round((np.array(q) * k - (s[1].start, s[0].start)) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
            return cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), soft)

        def grain(dx, dy, limit=4):                           # fine structure of the same surface, (dx, dy) further on
            dx, dy = round(dx * k), round(dy * k)
            near = to_lab(res[s[0].start + dy:s[0].stop + dy, s[1].start + dx:s[1].stop + dx])
            return np.clip(near - cv2.GaussianBlur(near, (0, 0), 6), -limit, limit)

        def base(clean, sx, sy):                              # wide light of the clean parts
            small = lambda z: cv2.resize(z.astype(np.float32), (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
            weight = cv2.GaussianBlur(small(clean), (0, 0), sx, sigmaY=sy) + 1e-6
            return np.dstack([cv2.resize(cv2.GaussianBlur(small(lab[..., i] * clean), (0, 0), sx, sigmaY=sy) / weight, (ww, hh), interpolation=cv2.INTER_LINEAR) for i in range(3)])
        lab = to_lab(res[s])
        L, a, b = (cv2.GaussianBlur(c, (0, 0), 1.5) for c in cv2.split(lab))
        yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
        Y, X = (yy + s[0].start) / k, (xx + s[1].start) / k
        new = lab.copy()
        put = lambda new, m, what: new * (1 - m[..., None]) + what * m[..., None]
        if n == "candle":
            things = np.maximum.reduce([area(q, 1.5) for q in (
                [(1743.6, 491), (1744.6, 486), (1746.8, 483.3), (1749, 486), (1750.6, 491)],
                [(1740.6, 491), (1755, 490.8), (1755.2, 498), (1755.7, 536), (1757.6, 574), (1761, 577), (1760.4, 581), (1768.8, 584.5), (1769, 606), (1761, 607), (1761, 616), (1735.4, 616), (1735, 585), (1741.6, 581.5), (1741.2, 577), (1745.2, 575.5), (1743.3, 545), (1742.3, 499)],
                [(1791.8, 483), (1793, 478), (1795, 475.3), (1797.5, 478), (1798.8, 483), (1798.8, 486), (1799.6, 500), (1799.5, 515), (1797.3, 537), (1796.5, 560), (1796.5, 580), (1802, 580), (1802, 616), (1759, 616), (1761, 606), (1773, 604), (1773.6, 597), (1775, 593), (1773.2, 587), (1776, 581), (1782.2, 580), (1783.2, 557), (1784.7, 530), (1786.5, 506), (1790.8, 488), (1792.2, 486)])])
            wall = area([(1684.5, 380), (1810, 380), (1810, 611), (1700, 611), (1698, 616), (1684.5, 616)]) * (1 - things) * smooth(Y, 405, 455)
            new = put(new, wall, np.dstack([np.full_like(L, 71.8), np.full_like(L, -4.6), np.full_like(L, -1.9)]) + grain(0, -200 if s[0].start > 200 * k else 0))
            hot = things * smooth(b, 14, 30) * area([(1738, 480), (1802, 472), (1802, 505), (1738, 505)])
            new[..., 1:] *= (1 - 0.4 * hot)[..., None]                                            # orange glow in the wax itself calmer
        elif n == "ghost":
            floor = area([(1500, 742), (1513, 736), (1553.5, 739), (1552.8, 786), (1556, 794), (1564, 794), (1572, 750), (1577.5, 750), (1577.5, 772), (1571, 800), (1570, 812), (1583, 812), (1580, 830), (1500, 830)], 2)
            hole = np.maximum(area([(1510, 743), (1550.8, 743), (1551.2, 786), (1545, 800), (1512, 800)], 4 * k), area([(1569, 766), (1579, 766), (1577, 782), (1570, 796), (1565, 796)], 1 * k)) * floor
            clean = floor * area([(1500, 746), (1550, 746), (1549, 782), (1540, 830), (1500, 830)]) 
            new = put(new, hole, base(clean, 9, 5) + grain(-60, 40))
        elif n == "door":                                     # sliver left of the steel leg; door wood one calm brown
            m = area([(1549, 700), (1557.3, 700), (1555.8, 742), (1549, 742)])
            moved = cv2.remap(lab, xx - 11 * k, yy - 0.77 * k, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            new = put(new, m, moved)
            sm = [cv2.GaussianBlur(new[..., i], (0, 0), 4) for i in (1, 2)]
            m = np.maximum(area([(1503.5, 636), (1517, 636), (1518, 712), (1518, 734.5), (1512.3, 734), (1512.6, 690), (1511, 677), (1506.5, 668), (1503.5, 665)]), area([(1512, 713.5), (1555.8, 717.5), (1555.8, 735), (1512, 734.5)])) * (1 - smooth(L, 50, 60)) * smooth(Y, 638, 668)
            new[..., 1] += m * 0.85 * (6 - sm[0]); new[..., 2] += m * 0.85 * (10 - sm[1])
        elif n == "table":
            table = np.maximum.reduce([area(q, 1.5) for q in (
                [(1617.4, 699), (1631, 691), (1684, 691), (1684, 714.5), (1644, 713.5), (1627, 710.8), (1618, 704.5)],
                [(1629.5, 711), (1644.6, 713), (1607, 824.5), (1600, 825), (1594.6, 840.5), (1585.4, 839.5), (1599, 794), (1614.4, 753)],
                [(1620.5, 750.5), (1635, 740.5), (1684, 716), (1684, 729), (1651, 743.5), (1624, 755)])])
            vase = area([(1660.2, 656.5), (1684, 656.5), (1684, 700.5), (1668, 700), (1660, 697), (1653.5, 692), (1651, 686), (1652, 680), (1656, 675), (1661, 672)], 1.5)
            table *= 1 - vase
            plants = smooth(np.hypot(a - 1, b + 14), 9, 14) * (1 - smooth(Y, 688, 694))
            edge = lambda x: 823.6 + (x - 1606) * 0.152        # where wall and floor meet
            wall = area([(1602.8, 600), (1682, 600), (1682, edge(1682)), (1602.8, edge(1602.8))]) * (1 - table) * (1 - vase)
            low = wall * smooth(Y, 696, 712)
            tone = np.dstack([37.2 - 4.5 * smooth(Y, 705, 835), np.full_like(L, 1.0), np.full_like(L, -14.3)])
            floor = area([(1595.5, 841), (1601, 826), (1606.5, edge(1606.5)), (1682, edge(1682)), (1682, 960), (1560, 960), (1575, 846)], 1.5) * (1 - table)
            goal = base(area([(1580, 866), (1615, 878), (1650, 890), (1650, 900), (1580, 900)]), 25, 25)
            goal[..., 0] = goal[..., 0] * (1 - 0.3 * smooth(X, 1600, 1682)) - 5 * (1 - smooth(Y, 828, 870)) * smooth(X, 1600, 1625)
            goal[..., 1], goal[..., 2] = 1.0, 3.4
            floor = floor * (1 - smooth(Y, 862, 896)) * smooth(X, 1588, 1596)
            above = wall * (1 - smooth(Y, 696, 712)) * (1 - plants) * smooth(Y, 612, 640)
            paint = (cv2.dilate(plants, np.ones((9, 9))) < 0.05).astype(np.float32) * wall
            mean = lambda c: cv2.GaussianBlur(c * paint, (0, 0), 6) / (cv2.GaussianBlur(paint, (0, 0), 6) + 1e-3)
            above *= smooth(cv2.GaussianBlur(paint, (0, 0), 6), 0.05, 0.3)
            new[..., 1] += above * (1 - mean(a)); new[..., 2] += above * (-14.3 - mean(b))
            spot = area([(1573, 823), (1590, 823), (1586, 838), (1573, 838)], 4) * (1 - table)
            new[..., 1] += spot * (1 - a); new[..., 2] += spot * (3.4 - b)
            new = put(new, low, tone + np.where((Y > 745)[..., None], grain(0, -352, 2.5), grain(0, -300, 2.5)))
            new = put(new, floor, goal + grain(-90, 60))
            new[..., 1:] *= (1 - 0.95 * table)[..., None]
            yellow = vase * smooth(b, 15, 30)
            new[..., 2] *= 1 - 0.12 * yellow
            new[..., 1] += yellow * (0.13 * new[..., 2] - cv2.GaussianBlur(new[..., 1], (0, 0), 3))
        elif n == "rim":                                      # thin cyan and yellow line between mint wall and piano
            m = np.maximum(smooth(-b, 3, 6), smooth(b, 2, 5)) * smooth(L, 25, 40) * area([(1692, 609), (1701, 609), (1701, 1058), (1692, 1058)])
            new[..., 1] += m * (-3 - a); new[..., 2] += m * (-1.5 - b)
        else:                                                 # dark streak (mirror image of the window post) and scuff mark on the floor
            hole = np.maximum(area([(1386, 736), (1399, 736), (1413, 850), (1420, 950), (1395, 950), (1391, 850)], 2 * k) * smooth(Y, 746, 758) * (1 - smooth(Y, 920, 950)), area([(1406, 1002), (1424, 1002), (1424, 1046), (1406, 1046)], 2 * k))
            clean = (hole < 0.03).astype(np.float32)
            new = put(new, hole, base(clean, 9, 5) + grain(50, 0))
        new = new.astype(np.float32)
        L0 = new[..., 0].copy()
        for _ in range(3):
            rgb = np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1)
            new[..., 0] += L0 - cv2.cvtColor(rgb, cv2.COLOR_BGR2LAB)[..., 0]
        out = np.clip(np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1) * 255 + rng.random(new.shape, dtype=np.float32), 0, 255).astype(np.uint8)
        on = (np.abs(new[..., 1:] - lab[..., 1:]).max(2) > 0.2) | (np.abs(L0 - lab[..., 0]) > 0.1)
        res[s] = np.where(on[..., None], out, res[s])
        seen[s] |= on
    return seen


def kitchen8(res, to_lab, rng):
    """Photo 07: window, its frame and corners, the navy wall beside it and the round mirror. a/b only."""
    h, w = res.shape[:2]
    k = w / W
    x0, y0, x1, y1 = 1330, 340, 1690, 745
    s = np.s_[round(y0 * k):round(y1 * k), round(x0 * k):round(x1 * k)]
    hh, ww = s[0].stop - s[0].start, s[1].stop - s[1].start

    def area(q, soft=1.2):
        m = np.zeros((hh, ww), np.uint8)
        cv2.fillPoly(m, [np.round((np.array(q) * k - (s[1].start, s[0].start)) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
        return cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), soft)
    lab = to_lab(res[s])
    L, a, b = (cv2.GaussianBlur(c, (0, 0), 1.5) for c in cv2.split(lab))
    Y = (np.mgrid[0:hh, 0:ww][0].astype(np.float32) + s[0].start) / k
    c = np.hypot(a, b)
    new = lab.copy()
    leaf = smooth(c, 14, 20) * smooth(-a, 4, 8) * smooth(b, 6, 12) * np.maximum(area([(1328, 420), (1377, 420), (1377, 442), (1360, 446), (1364, 470), (1328, 470)], 3), area([(1512, 672), (1560, 672), (1560, 702), (1512, 702)], 3))
    own = np.maximum(leaf, smooth(a, 10, 18))                 # plants, grass, red chair, bricks
    # view through the glass, sheer curtain edge, sills
    panes = np.maximum.reduce([area(q) for q in (
        [(1336, 434), (1358, 428), (1470.6, 407), (1470.6, 436), (1358, 449)], [(1336, 449), (1358, 456.5), (1470.6, 441.5), (1470.6, 664), (1380, 716), (1364, 716), (1362, 702), (1336, 696)],
        [(1432, 706), (1449, 708), (1449, 723), (1432, 719)], [(1502.5, 404), (1600.5, 389), (1600.5, 418), (1504, 431)],
        [(1515.2, 449.5), (1587.3, 440.5), (1587.3, 657), (1557, 656), (1562, 716.5), (1515.2, 713)])])
    light = smooth(L, 42, 58)
    keep = light * 0.12 + (1 - light) * np.where(b > 0, 1 - 0.65 * smooth(b, 1, 4), 1 - 0.5 * smooth(-b, 1, 4))
    m = panes * (1 - own)
    new[..., 1] *= 1 - m * (1 - np.where(a < -4, np.maximum(keep, 1 - light), keep))           # dark green doors keep their green
    new[..., 2] *= 1 - m * (1 - keep)
    # wood of door and window: one calm brown
    wood = np.maximum(np.maximum(area([(1500.8, 404), (1502, 404), (1504, 431), (1601, 418), (1601, 662), (1587.8, 660), (1587.8, 440), (1514.8, 449), (1514.8, 664), (1500.8, 664)]),
                                 area([(1358, 449), (1471, 435.5), (1471, 408), (1474.8, 407), (1474.8, 663), (1471, 663), (1471, 441), (1358, 456.5)])) * (1 - panes), 0)
    metal = np.maximum(area([(1590.8, 600), (1597.5, 600), (1597.5, 633.5), (1590.8, 633.5)], 2), area([(1572, 610), (1592, 610), (1592, 616), (1572, 616)], 2))
    wood = wood * (1 - metal) * (1 - smooth(L, 60, 72)) * (1 - smooth(a, 26, 34))
    size = cv2.GaussianBlur(wood, (0, 0), 4) + 1e-3
    new[..., 1] += wood * 0.9 * (6 - cv2.GaussianBlur(a * wood, (0, 0), 4) / size); new[..., 2] += wood * 0.9 * (10 - cv2.GaussianBlur(b * wood, (0, 0), 4) / size)
    # concrete post, red line where ceiling and window meet, yellow rim of the brown chair
    grey = area([(1475.5, 410), (1497.5, 405), (1497.5, 668), (1475.5, 664)]) * (1 - smooth(a, 6, 12))
    line = np.maximum(area([(1356, 424), (1474, 402.5), (1474, 409), (1356, 430.5)]), area([(1500, 401), (1601, 386), (1601, 392), (1500, 407)])) * (1 - leaf)
    rim = area([(1559, 677), (1567, 677), (1567, 716), (1559, 716)]) * smooth(b, 12, 20) * (1 - smooth(a, 7, 12))
    new[..., 1:] *= (1 - np.maximum.reduce([0.92 * grey, 0.9 * line, 0.8 * rim]))[..., None]
    # round mirror: its white parts neutral, bricks and room in it calmer
    glass = [(1684, 485), (1664, 493), (1645, 511), (1631, 539), (1627.5, 565), (1631, 590), (1640, 606), (1684, 606)]
    mirror = area(glass) * area([(1600, 480), (1681, 480), (1681, 594), (1600, 594)], 3)
    m = mirror * (1 - smooth(a, 7, 13)) * (1 - leaf)
    new[..., 1:] *= (1 - m * (0.55 + 0.35 * smooth(L, 55, 70)))[..., None]
    # navy wall: one blue from the ceiling down
    plants = smooth(np.hypot(a - 2, b + 14), 9, 14)
    navy = area([(1601.8, 358), (1681, 347.5), (1681, 720), (1601.8, 740)]) * (1 - cv2.dilate(area(glass), np.ones((5, 5)))) * (1 - plants)
    paint = (cv2.dilate(plants, np.ones((9, 9))) < 0.05).astype(np.float32) * navy
    size = cv2.GaussianBlur(paint, (0, 0), 5)
    navy = navy * smooth(size, 0.05, 0.3) * (1 - smooth(Y, 660, 690))
    new[..., 1] += navy * (1 - cv2.GaussianBlur(a * paint, (0, 0), 5) / (size + 1e-3)); new[..., 2] += navy * (-14.3 - cv2.GaussianBlur(b * paint, (0, 0), 5) / (size + 1e-3))
    # coloured line on the corner of the mint wall
    m = area([(1680.6, 345), (1686, 345), (1686, 745), (1680.6, 745)], 1) * smooth(L, 52, 62) * (1 - smooth(b, 14, 22))
    new[..., 1] += m * (-4.6 - a); new[..., 2] += m * (-1.9 - b)
    L0 = lab[..., 0]
    new = new.astype(np.float32)
    for _ in range(3):
        rgb = np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1)
        new[..., 0] += L0 - cv2.cvtColor(rgb, cv2.COLOR_BGR2LAB)[..., 0]
    out = np.clip(np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1) * 255 + rng.random(new.shape, dtype=np.float32), 0, 255).astype(np.uint8)
    on = np.abs(new[..., 1:] - lab[..., 1:]).max(2) > 0.2
    res[s] = np.where(on[..., None], out, res[s])
    seen = np.zeros((h, w), bool)
    seen[s] = on
    return seen


def room8(res, to_lab, rng):
    """Photo 08, second step: casts on furniture, door, window and small things. a/b only; the same door and floor as in photo 07."""
    h, w = res.shape[:2]
    k = w / W
    seen = np.zeros((h, w), bool)
    boxes = {"top": (300, 0, 960, 500), "pipe": (945, 160, 1085, 862), "table": (0, 640, 745, 1200), "red": (795, 780, 1195, 1090), "pane": (1196, 0, 1312, 1000), "door": (1355, 0, 1800, 1200), "spot": (0, 280, 40, 350), "sill": (1190, 855, 1480, 1200)}
    for n, (x0, y0, x1, y1) in boxes.items():
        s = np.s_[round(y0 * k):round(y1 * k), round(x0 * k):round(x1 * k)]
        hh, ww = s[0].stop - s[0].start, s[1].stop - s[1].start

        def area(q, soft=1.2):
            m = np.zeros((hh, ww), np.uint8)
            cv2.fillPoly(m, [np.round((np.array(q) * k - (s[1].start, s[0].start)) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
            return cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), soft)

        def low(i, m, sigma):                                 # wide colour of the masked surface
            q = cv2.resize(np.dstack([lab[..., i] * m, m]), (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
            q = cv2.GaussianBlur(q, (0, 0), sigma)
            return cv2.resize(q[..., 0] / (q[..., 1] + 1e-3), (ww, hh), interpolation=cv2.INTER_LINEAR)
        lab = to_lab(res[s])
        L, a, b = (cv2.GaussianBlur(c, (0, 0), 1.5) for c in cv2.split(lab))
        c = np.hypot(a, b)
        new = lab.copy()

        def fade(m):
            new[..., 1:] *= (1 - m)[..., None]
        if n == "top":
            leaf = smooth(-a, 3, 7) * smooth(b, 4, 9)
            posts = np.maximum.reduce([area(q) for q in ([(552, 0), (568, 0), (570, 114), (554, 96)], [(660, 0), (673, 4), (674, 242), (663, 230)], [(666, 0), (674, 0), (731, 112), (720, 118)], [(720, 113), (730, 113), (730, 320), (720, 306)])])
            beam = area([(300, 0), (470, 0), (735, 318), (735, 351), (690, 351)]) * (1 - smooth(c, 10, 15))
            behind = area([(470, 0), (660, 0), (660, 215), (640, 215)]) * smooth(a, -4, 0) * smooth(L, 50, 62)
            canvas = area([(787, 243), (945, 239), (945, 476), (787, 477)]) * smooth(L, 66, 74) * (1 - smooth(c, 8, 13))
            fade(np.maximum.reduce([0.9 * posts, 0.85 * beam, 0.85 * behind, 0.85 * canvas]) * (1 - leaf))
            plant = leaf * (1 - area([(780, 230), (950, 230), (950, 485), (780, 485)]))
            much = np.hypot(new[..., 1], new[..., 2]) + 1e-3
            new[..., 1:] *= (1 - plant * (1 - np.where(much > 26, (26 + (much - 26) * 0.65) / much, 1)))[..., None]       # leaves as in photo 02
        elif n == "pipe":
            fade(np.maximum(0.92 * area([(1030, 165), (1073, 165), (1073, 206), (1066, 602), (1044, 602), (1044, 206), (1030, 206)]), 0.75 * area([(951, 664), (1016, 667), (1016, 810), (951, 802)])))
        elif n == "table":
            holder = area([(96, 786), (180, 786), (180, 850), (166, 860), (170, 945), (213, 950), (213, 985), (130, 1010), (56, 1008), (60, 985), (112, 940), (112, 860), (96, 850)], 3)
            chairs = np.maximum(area([(519, 901), (530, 896), (600, 868), (680, 832), (701, 811), (704, 781), (714, 765), (725, 760), (736, 771), (742, 800), (742, 896), (730, 971), (701, 1056), (672, 1152), (666, 1200), (498, 1200), (511, 1109), (519, 987)], 2),
                                area([(148, 1200), (185, 1168), (222, 1146), (246, 1150), (256, 1172), (256, 1200)], 2))
            top = np.maximum(area([(0, 912), (122, 873), (240, 837), (690, 841), (680, 860), (519, 1200), (0, 1200)]), area([(680, 1050), (708, 1050), (708, 1200), (680, 1200)])) * (1 - holder) * (1 - chairs) * smooth(-a, 3, 6) * (1 - smooth(b, 1, 5))
            new[..., 1] += top * (-7 - low(1, top, 5)); new[..., 2] += top * (-4 - low(2, top, 5))
            fade(0.8 * holder * smooth(L, 60, 72) * (1 - smooth(c, 12, 18)))
            skin = chairs * smooth(L, 14, 24)
            la, lb = low(1, skin, 2), low(2, skin, 2)
            shiny = smooth(L, 55, 80)
            new[..., 1] += skin * 0.85 * (np.clip(la, 15 - 7 * shiny, 20) - la); new[..., 2] += skin * 0.85 * (np.clip(lb, 21 - 9 * shiny, 25) - lb)
            fade(0.92 * area([(97, 650), (125.5, 650), (125.5, 676), (97, 676)]))                  # light switch
            fade(0.9 * area([(655, 1200), (668, 1150), (686, 1090), (689, 1200)]) * smooth(-b, 2, 5) * (1 - chairs))
        elif n == "spot":                                     # last orange patch on the wall
            fade(0.95 * area([(-20, 270), (32, 270), (32, 342), (-20, 342)], 3))
        elif n == "sill":                                     # coloured rims between floor and window
            fade(0.85 * area([(1199, 866), (1206, 866), (1312, 985), (1338, 1044), (1362, 1046), (1480, 1192), (1480, 1212), (1356, 1056), (1330, 1053), (1300, 1000), (1199, 884)], 3) * smooth(c, 4, 7) * (1 - smooth(a, 14, 20)))
        elif n == "red":
            chair = area([(890, 870), (960, 855), (1080, 800), (1170, 784), (1192, 795), (1175, 972), (1080, 950), (1062, 1088), (895, 1012)]) * smooth(a, 9, 16) * smooth(L, 8, 15)
            la, lb = low(1, chair, 2), low(2, chair, 2)
            ga = np.clip(la, 36, 50)
            new[..., 1] += chair * 0.85 * (ga - la); new[..., 2] += chair * 0.9 * (0.52 * ga - lb)
            fade(0.92 * np.maximum(area([(899, 1001), (910, 1001), (1048, 1050), (1060, 1066), (1058, 1086), (899, 1023)]), area([(1078, 925), (1157, 942), (1171, 962), (1168, 971), (1078, 948)])) * (1 - smooth(a, 7, 13)))
            m = area([(842, 832), (850, 832), (850, 888), (800, 888), (811, 877), (829, 862), (840, 846)]) * smooth(-b, 1, 5)
            new[..., 1] += m * (1.1 - a); new[..., 2] += m * (3.4 - b)
        elif n == "pane":
            leaf = smooth(-a, 3, 7) * smooth(b, 8, 14)
            view = area([(1198, 0), (1310, 0), (1310, 990), (1198, 868)])
            warm = smooth(a, 1, 4)
            fade(view * (1 - leaf) * (0.9 - 0.3 * warm))
        else:
            glass = area([(1438, 0), (1517, 0), (1517, 1147), (1386.5, 1014), (1386.5, 64)])
            wood = area([(1360, 0), (1618.5, 0), (1622.5, 1200), (1474, 1200), (1360, 1048)]) * (1 - glass)
            metal = np.maximum.reduce([area(q) for q in ([(1534, 609), (1547, 609), (1547, 759), (1534, 759)], [(1460, 656), (1545, 656), (1545, 675), (1460, 671)], [(1350, 85), (1365, 85), (1365, 124), (1350, 124)],
                                                            [(1350, 160), (1365, 160), (1365, 199), (1350, 199)], [(1350, 520), (1364, 520), (1364, 558), (1350, 558)], [(1350, 918), (1364, 918), (1364, 958), (1350, 958)])])
            wood = np.maximum(wood * (1 - metal), area([(1635.5, 0), (1641, 0), (1641.5, 1200), (1637, 1200)]))
            tone = smooth(L, 7, 24)
            new[..., 1] += wood * 0.95 * (8.5 * tone - cv2.GaussianBlur(lab[..., 1], (0, 0), 3)); new[..., 2] += wood * 0.95 * (13 * tone - cv2.GaussianBlur(lab[..., 2], (0, 0), 3))
            fade(0.9 * np.maximum(metal, area([(1621, 0), (1635.5, 0), (1637, 1200), (1623, 1200)])))
            fade(0.9 * area([(1358, -5), (1380, -5), (1359, 18)]) * smooth(L, 50, 62))
            Y = (np.mgrid[0:hh, 0:ww][0].astype(np.float32) + s[0].start) / k
            right = area([(1641.5, 0), (1802, 0), (1802, 1200), (1642, 1200)])
            brick = smooth(a, 5, 10) * (1 - smooth(Y, 735, 765))
            fade(right * (0.82 - 0.57 * brick))
            leaf = smooth(-a, 3, 7) * smooth(b, 6, 12)
            fade(0.35 * glass * leaf)
        L0 = lab[..., 0]
        new = new.astype(np.float32)
        for _ in range(3):
            rgb = np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1)
            new[..., 0] += L0 - cv2.cvtColor(rgb, cv2.COLOR_BGR2LAB)[..., 0]
        out = np.clip(np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1) * 255 + rng.random(new.shape, dtype=np.float32), 0, 255).astype(np.uint8)
        on = np.abs(new[..., 1:] - lab[..., 1:]).max(2) > 0.2
        res[s] = np.where(on[..., None], out, res[s])
        seen[s] |= on
    return seen


def compare(name, before, after):
    """NN_compare.jpg: the original and the result side by side, BEFORE and AFTER written above them."""
    pair = np.hstack([before, np.full((H, 10, 3), 255, np.uint8), after])
    strip = np.full((90, pair.shape[1], 3), 255, np.uint8)
    for text, x in (("BEFORE", W // 2), ("AFTER", W + 10 + W // 2)):
        wide = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 1.8, 3)[0][0]
        cv2.putText(strip, text, (x - wide // 2, 64), cv2.FONT_HERSHEY_DUPLEX, 1.8, (30, 30, 30), 3, cv2.LINE_AA)
    cv2.imwrite(str(ROOT / f"{name}_compare.jpg"), np.vstack([strip, pair]), [cv2.IMWRITE_JPEG_QUALITY, 93])


def main():
    name = sys.argv[1]
    src = cv2.imread(str(ROOT / f"{name}_true.jpg"))
    h, w = src.shape[:2]
    small = cv2.resize(src, (W, H), interpolation=cv2.INTER_AREA)
    to_lab = lambda x: cv2.cvtColor(x.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    lab = to_lab(small)
    parts = masks(name, lab)
    d = np.zeros((H, W, 2), np.float32)
    scale = np.ones((H, W, 2), np.float32)
    for kind, m in parts:
        inside = (m > 0.6).astype(np.float32)
        fine, wide = 2.0, 5.0
        for i in (0, 1):
            low = blur_inside(lab[..., i + 1], inside, wide if kind == "floor" else fine)
            if kind == "mint":                                # painted wall: only the blue window light goes, its own green stays
                move = 0.9 * np.maximum((-4.0, 0.0)[i] - low, 0)
            elif kind == "cold floor":                        # to the clean floor beside it
                inside = (m > 0.02).astype(np.float32)
                lack = np.maximum(3.4 - blur_inside(lab[..., 2], inside, 3), 0)      # how much too blue; 0 on clean floor
                move = lack if i else (1.1 - blur_inside(lab[..., 1], inside, 3)) * smooth(lack, 0, 5)
            elif kind == "mint wall":                         # its clean colour, measured on the same paint in photo 09
                move = (-4.5, 0.5)[i] - low
            elif kind == "niche":                             # calm greige, the lamp still warms it a little
                move = 0.85 * ((1.0, 4.5)[i] - low)
            elif kind == "shine":                             # blue window light on wood: to the pale warm sheen beside it
                bright = blur_inside(lab[..., 0], inside, wide)
                low = blur_inside(lab[..., i + 1], inside, 4)
                goal = {"03": ([8, 5.5, 2.5], [17, 12.5, 7]), "05": ([5, 3, 2], [17, 14.5, 7])}.get(name, ([6, 4.5, 2], [11, 9, 6]))      # 05: the clean floor beside it
                move = np.interp(bright, [60, 75, 90], goal[i]).astype(np.float32) - low
                if name in ("03", "05"):
                    move = np.maximum(move, 0)
                    if i == 0 and name == "03":                                # no pink patches: a at most half of b
                        wood = np.maximum(blur_inside(lab[..., 2], inside, 4), np.interp(bright, [60, 75, 90], goal[1]).astype(np.float32))
                        move = np.minimum(low + move, 0.5 * wood) - low
            elif kind == "cream":                             # orange lamp light on the cream sofa
                move = np.minimum((2.6, 11.5)[i] - blur_inside(lab[..., i + 1], inside, 4), 0)
            elif kind == "lamp wood":                         # down to the colour of the clean wood; dark boards may hold a little more
                bright = blur_inside(lab[..., 0], inside, wide)
                low = blur_inside(lab[..., i + 1], inside, 3)
                move = np.minimum(np.interp(bright, [40, 52, 65], ([14, 12, 10], [27, 24, 21.5])[i]).astype(np.float32) - low, 0)
                if name == "03":                              # much stronger light: scaled, so black shadows do not turn blue
                    scale[..., i] += m * move / np.maximum(low, 3)
                    move = np.zeros_like(low)
            elif kind == "stone foot":
                move = (0.8, 4.0)[i] - low
            elif kind == "curtain":
                move = (0.3, 1.2)[i] - low
            elif kind in ("shade", "gloss"):
                move = np.zeros_like(low)                     # done per pixel below, its threads are red and black
            else:
                move = (FLOOR[name][i] if kind == "floor" else 0) - low
            d[..., i] += m * np.where(blur_inside(inside, np.ones_like(inside), fine) > 1e-3, move, 0)
    total = np.sum([m for _, m in parts], axis=0)
    d[total < 0.01] = 0
    up = lambda q: cv2.resize(q, (w, h), interpolation=cv2.INTER_LINEAR)
    d, scale = up(d), up(scale)
    mute = up(sum((m for k, m in parts if k in ("shade", "gloss")), np.zeros((H, W), np.float32)).astype(np.float32))[..., None]
    res = src.copy()
    rng = np.random.default_rng(0)
    for y in range(0, h, 512):
        s = slice(y, y + 512)
        new = to_lab(src[s])
        L0 = new[..., 0].copy()
        new[..., 1:] = (new[..., 1:] * scale[s] + d[s]) * (1 - 0.95 * mute[s])
        for _ in range(3):                                    # keep L where the new colour does not fit into RGB
            rgb = np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1)
            new[..., 0] += L0 - cv2.cvtColor(rgb, cv2.COLOR_BGR2LAB)[..., 0]
        rgb = np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1) * 255
        out = np.clip(rgb + rng.random(rgb.shape, dtype=np.float32), 0, 255).astype(np.uint8)
        res[s] = np.where((np.abs(d[s]).max(2, keepdims=True) > 0.02) | (scale[s].min(2, keepdims=True) < 0.999) | (mute[s] > 0.01), out, src[s])
    extra = second_pass(name, res, to_lab, rng) if name in TILES else np.zeros((h, w), bool)
    if name == "03":
        extra |= under_sofa(res, to_lab, rng)
    if name == "05":
        extra |= whole_room(res, to_lab, rng)
    if name == "06":
        extra |= patio(res, to_lab, rng)
        extra |= patio2(res, to_lab, rng)
        extra |= under6(res, to_lab, rng)
        extra |= lighter_ceiling(res, to_lab, rng)
    if name == "07":
        extra |= kitchen(res, to_lab, rng)
        own = stools((w, h)) > 0.5                 # the stools stay pixel for pixel
        res[own] = src[own]
        extra &= ~own
        extra |= kitchen2(res, to_lab, rng)        # later the user asked for the stools too, colour only
        extra |= kitchen3(res, to_lab, rng)
        extra |= lamp_glow(res, to_lab, rng)
        extra |= kitchen5(res, to_lab, rng)
        extra |= kitchen6(res, to_lab, rng)
        extra |= kitchen7(res, to_lab, rng)
        extra |= kitchen8(res, to_lab, rng)
    if name == "08":
        extra |= room8(res, to_lab, rng)
    print(name, "pixels changed outside the mask:", int(((res != src).any(-1) & (up(total.astype(np.float32)) <= 0) & ~extra).sum()))
    total = np.maximum(total, cv2.resize(extra.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA))
    if "mask" in sys.argv:                         # only the black and white mask (white: will change); final and compare stay as they are
        cv2.imwrite(str(ROOT / "masks" / f"{name}_correction_bw.jpg"), (total.clip(0, 1) * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])
        overlay(name, small, parts)
        if len(sys.argv) > 3:
            cv2.imwrite(sys.argv[3], res)
            np.save(sys.argv[3] + ".npy", total)
        return
    cv2.imwrite(str(ROOT / f"{name}_final.jpg"), res, [cv2.IMWRITE_JPEG_QUALITY, 98, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
    if name in ("05", "07"):
        cv2.imwrite(str(ROOT / "masks" / f"{name}_correction_bw.jpg"), (total.clip(0, 1) * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])
    if name != "05":                               # 05 has its own overlay of all categories
        overlay(name, small, parts + [("white", np.maximum(total.clip(0, 1) - np.sum([m for _, m in parts], axis=0).clip(0, 1), 0))] if name in ("06", "07") else parts)
    saved = cv2.imread(str(ROOT / f"{name}_final.jpg"))
    end = cv2.resize(saved, (W, H), interpolation=cv2.INTER_AREA)
    compare(name, small, end)
    new = to_lab(end)
    sharp = [cv2.Laplacian(cv2.cvtColor(q, cv2.COLOR_BGR2GRAY).astype(np.float32), cv2.CV_32F) for q in (src, saved)]
    for (kind, m), k in zip(parts, range(99)):
        s = m > 0.9
        if s.mean() < 0.002:
            continue
        S = cv2.resize(s.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        spread = lambda q: np.percentile(np.hypot(q[..., 1], q[..., 2])[s], 95)
        print(f"  {k} {kind:6s} {lab[s].mean(0).round(1)} -> {new[s].mean(0).round(1)}  chroma p95 {spread(lab):.1f} -> {spread(new):.1f}  sharpness {100 * sharp[1][S].var() / sharp[0][S].var():.1f}%")
    dl = np.abs(new[..., 0] - lab[..., 0])
    print(f"  L change inside the mask: mean {dl[total > 0.5].mean():.2f}, p99 {np.percentile(dl[total > 0.5], 99):.2f}")
    s = total == 0
    print(f"  outside {lab[s].mean(0).round(2)} -> {new[s].mean(0).round(2)}")


if __name__ == "__main__":
    main()
