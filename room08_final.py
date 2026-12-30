"""Photo 08: colour cast off the white walls, ceiling, white doors and grey metal frames, only inside the mask of room08_categories.py.

LAB a/b only: the wide a/b of each place is taken off, the fine differences stay. Writes 08_final.jpg, final/08_final.png, 08_compare.jpg, 08_zoom_deewar.jpg, 08_zoom_frame.jpg.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE / "color casting v2"))
from living_final import compare                              # noqa: E402
from living_fix import smooth                                 # noqa: E402
from room08_categories import guided, polygon                 # noqa: E402

W, H = 1800, 1200
to_lab = lambda x: cv2.cvtColor(x.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)


METAL = [[(1534, 609), (1547, 609), (1547, 759), (1534, 759)], [(1460, 656), (1545, 656), (1545, 675), (1460, 671)], [(1350, 85), (1365, 85), (1365, 124), (1350, 124)], [(1350, 160), (1365, 160), (1365, 199), (1350, 199)],
         [(1350, 520), (1364, 520), (1364, 558), (1350, 558)], [(1350, 918), (1364, 918), (1364, 958), (1350, 958)]]      # door handle and hinges


FABRIC = [(1079, 926), (1082, 912), (1096, 900), (1107, 894), (1110, 938), (1095, 934)]      # inside of the red chair, was taken for floor


def blue_light(res, mask, rng):
    """Asked for after the white parts: blue window light off the floor (to the floor of photo 07) and off the brown door wood. a/b only."""
    h, w = res.shape[:2]
    z = np.load(HERE / "room08_work/categories.npz")
    is_ = lambda n: (z["index"] == list(z["names"]).index(n)).astype(np.uint8)
    light = to_lab(cv2.resize(res, (3600, 2400), interpolation=cv2.INTER_AREA))
    floor = is_("floor") | (polygon([(1202, 865), (1309, 987), (1309, 1017), (1199, 882)]) > 127).astype(np.uint8) * is_("window frame")      # with the strip right along the window sill
    floor[polygon(FABRIC) > 127] = 0
    edge = cv2.dilate(floor, np.ones((5, 5))) - cv2.erode(floor, np.ones((5, 5)))
    floor = np.where(edge > 0, guided(light[..., 0] / 100, floor.astype(np.float32)), floor).astype(np.float32)
    wood = np.maximum(polygon([(1360, -5), (1618.5, -5), (1622.5, 1205), (1474, 1205), (1360, 1048)]), polygon([(1636.5, -5), (1641.5, -5), (1642, 1205), (1638, 1205)])) / 255 * is_("window frame")
    for q in METAL:
        wood = wood * (1 - polygon(q) / 255)
    rim = (polygon([(1308, -5), (1311, -5), (1311, 985), (1308, 985)]) / 255).astype(np.float32)
    small, m = cv2.resize(light, (W, H), interpolation=cv2.INTER_AREA), (cv2.resize(floor, (W, H), interpolation=cv2.INTER_AREA) > 0.9).astype(np.float32)
    cast = np.zeros((H, W, 2), np.float32)
    for sigma in (12, 5, 2):
        weight = cv2.GaussianBlur(m, (0, 0), sigma)[..., None]
        cast = np.where(weight > 0.05, cv2.GaussianBlur(small[..., 1:] * m[..., None], (0, 0), sigma) / (weight + 1e-6), cast)
    up = lambda q: cv2.resize(q.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    cast, floor, wood, rim = up(cast), up(floor), up(wood), up(rim)
    before = res.copy()
    for y in range(0, h, 512):
        s, wide = slice(y, y + 512), slice(max(y - 48, 0), y + 560)
        off = y - wide.start
        lab = to_lab(before[wide])
        L, a, b = (cv2.GaussianBlur(c, (0, 0), 3)[off:off + 512] for c in cv2.split(lab))
        wa, wb = (cv2.GaussianBlur(c, (0, 0), 12)[off:off + 512] for c in cv2.split(lab)[1:])
        new = lab[off:off + 512].copy(); L0 = new[..., 0].copy()
        new[..., 1:] += floor[s][..., None] * (np.array((1.1, 3.4), np.float32) - cast[s])
        blue = wood[s] * (1 - smooth(wb - 1.05 * wa, -1, 5)) * smooth(L, 5, 12) * (1 - smooth(L, 56, 66) * (np.arange(w) < 1400 * w / W))          # wood is brown where b is well above a
        tone = smooth(L, 7, 24)
        new[..., 1] += blue * (13 * tone - a); new[..., 2] += blue * (20 * tone - b)
        line = rim[s] * smooth(-b, 3, 7)
        new[..., 1:] *= 1 - 0.95 * line[..., None]
        for _ in range(3):
            rgb = np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1)
            new[..., 0] += L0 - cv2.cvtColor(rgb, cv2.COLOR_BGR2LAB)[..., 0]
        out = np.clip(np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1) * 255 + rng.random(new.shape, dtype=np.float32), 0, 255).astype(np.uint8)
        on = np.maximum.reduce([floor[s], blue, line])
        res[s] = np.where(on[..., None] > 0.01, out, res[s])
        mask[s] = np.maximum(mask[s], np.where(on > 0.01, on, 0))


def furniture(res, mask, rng):
    """Asked for last: blue light off the table (one pale mint) and off the steel rails of the red chair, brown light off its sides (one red). a/b only."""
    k = res.shape[1] / W
    z = np.load(HERE / "room08_work/categories.npz")
    is_ = lambda n: (z["index"] == list(z["names"]).index(n)).astype(np.float32)
    rails = np.maximum(polygon([(899, 1001), (910, 1001), (1048, 1050), (1060, 1066), (1058, 1086), (899, 1023)]), polygon([(1078, 925), (1157, 942), (1171, 962), (1168, 971), (1078, 948)])) / 255
    for name, (x0, y0, x1, y1) in {"table": (0, 830, 745, 1200), "chair": (885, 780, 1200, 1095)}.items():
        s = np.s_[round(y0 * k):round(y1 * k), round(x0 * k):round(x1 * k)]
        hh, ww = s[0].stop - s[0].start, s[1].stop - s[1].start
        cut = lambda q: cv2.resize(q[y0 * 2:y1 * 2, x0 * 2:x1 * 2].astype(np.float32), (ww, hh), interpolation=cv2.INTER_LINEAR)
        lab = to_lab(res[s])
        L, a, b = (cv2.GaussianBlur(c, (0, 0), 1.5) for c in cv2.split(lab))
        own, new = cut(np.maximum(is_(name), polygon(FABRIC) / 255 if name == "chair" else 0)), lab.copy()

        def low(i, m, sigma):                                 # wide colour of the masked surface
            q = cv2.GaussianBlur(cv2.resize(np.dstack([lab[..., i] * m, m]), (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA), (0, 0), sigma)
            return cv2.resize(q[..., 0] / (q[..., 1] + 1e-3), (ww, hh), interpolation=cv2.INTER_LINEAR)
        if name == "table":                                   # not the orange and blue discs
            m = own * smooth(-a, 3, 6) * (1 - smooth(b, 1, 5))
            new[..., 1] += m * (-7 - low(1, m, 4)); new[..., 2] += m * (-4 - low(2, m, 4))
        else:
            m = own * smooth(a, 9, 16) * smooth(L, 8, 15)
            la, lb = low(1, m, 2), low(2, m, 2)
            goal = np.clip(la, 36, 50)
            new[..., 1] += m * 0.9 * (goal - la); new[..., 2] += m * 0.9 * (0.52 * goal - lb)
            steel = cut(rails) * own * (1 - smooth(a, 7, 13))
            new[..., 1:] *= (1 - 0.95 * steel)[..., None]
            m = np.maximum(m, steel)
        L0, new = lab[..., 0], new.astype(np.float32)
        for _ in range(3):
            rgb = np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1)
            new[..., 0] += L0 - cv2.cvtColor(rgb, cv2.COLOR_BGR2LAB)[..., 0]
        out = np.clip(np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1) * 255 + rng.random(new.shape, dtype=np.float32), 0, 255).astype(np.uint8)
        res[s] = np.where(m[..., None] > 0.01, out, res[s])
        mask[s] = np.maximum(mask[s], np.where(m > 0.01, m, 0))


def whole_room(res, src, mask, rng):
    """Asked for after the furniture: every cast left in the room (halo at the extension board, sofa, yellow strip under the beam, beam, railing, pipe). a/b only."""
    k = res.shape[1] / W
    z = np.load(HERE / "room08_work/categories.npz")
    is_ = lambda *n: np.isin(z["index"], [list(z["names"]).index(q) for q in n]).astype(np.float32)
    poly = lambda *qs: np.maximum.reduce([polygon(q) for q in qs]).astype(np.float32) / 255
    white, sofa, chair, paint, holder = is_("wall", "ceiling", "white door / frame"), is_("sofa / lamp"), is_("chair"), is_("painting"), is_("candle holder")
    strip = poly([(285, -5), (330, -5), (430, 80), (560, 192), (700, 318), (700, 352), (560, 236), (430, 128)])
    beam = poly([(300, -5), (470, -5), (738, 316), (738, 353), (690, 353)])
    posts = poly([(551, -5), (569, -5), (571, 116), (553, 98)], [(659, -5), (674, -5), (675, 244), (662, 232)], [(664, -5), (676, -5), (733, 112), (733, 322), (719, 308), (719, 119)])
    behind = poly([(470, -5), (735, -5), (735, 316)]) * (1 - posts)
    pipe = poly([(1028, 163), (1075, 163), (1075, 208), (1068, 604), (1042, 604), (1042, 208), (1028, 208)]) * (1 - white)
    board = poly([(838, 800), (955, 800), (955, 838), (890, 840), (838, 842)]) * (1 - sofa) * (1 - is_("stove", "floor"))
    glass = poly([(951, 664), (1016, 667), (1016, 810), (951, 802)]) * is_("stove")
    side = poly([(418, 780), (558, 780), (558, 842), (418, 842)]) * sofa
    side_all = poly([(418, 782), (480, 780), (548, 782), (556, 796), (548, 818), (530, 842), (418, 842)])
    throw = poly([(738, 738), (830, 738), (842, 752), (823, 770), (815, 800), (807, 850), (801, 890), (740, 880)])
    pillow = poly([(578, 690), (686, 690), (686, 772), (578, 772)]) * sofa
    frame, curtain = is_("window frame"), is_("curtain")
    bar = poly([(1195, 268), (1308.6, 102), (1308.6, 171), (1252, 240), (1225, 270), (1204, 297), (1195, 297)])
    pane = poly([(1199, -5), (1231, -5), (1231, 226), (1199, 270)], [(1199, 290), (1207, 292), (1231, 264), (1231, 870), (1199, 843)])      # cyan edge of the left window
    rims = np.maximum(frame, poly([(1200, 842), (1309, 950), (1309, 990), (1200, 872)], [(1290, 715), (1309, 715), (1309, 945), (1290, 930)]))      # only where blue
    wood = np.maximum(polygon([(1360, -5), (1618.5, -5), (1622.5, 1205), (1474, 1205), (1360, 1048)]), polygon([(1636.5, -5), (1641.5, -5), (1642, 1205), (1638, 1205)])).astype(np.float32) / 255 * frame
    for q in METAL:
        wood = wood * (1 - polygon(q).astype(np.float32) / 255)
    canvas = np.median(to_lab(cv2.resize(src, (W, H), interpolation=cv2.INTER_AREA))[250:470, 950:965, 1:].reshape(-1, 2), 0)      # and beside the painting
    print("light beside the painting", canvas.round(1))
    h = res.shape[0]
    before = res.copy()
    for y in range(0, h, 512):
        s, wide = slice(y, min(y + 512, h)), slice(max(y - 48, 0), y + 560)
        off, n = y - wide.start, min(512, h - y)
        rows = np.s_[wide.start:min(wide.stop, h)]

        def cut(q):                                           # category mask of these rows at full size, thin soft edge
            m = cv2.warpAffine(q, np.float32([[2 / k, 0, 1 / k - 0.5], [0, 2 / k, (rows.start + 0.5) * 2 / k - 0.5]]), (res.shape[1], rows.stop - rows.start), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
            return cv2.GaussianBlur(m, (0, 0), 1.2)[off:off + n]
        lab = to_lab(before[rows])
        L, a, b = (cv2.GaussianBlur(c, (0, 0), 1.5)[off:off + n] for c in cv2.split(lab))
        wa, wb = (cv2.GaussianBlur(c, (0, 0), 8)[off:off + n] for c in cv2.split(lab)[1:])
        new = lab[off:off + n].copy(); L0 = new[..., 0].copy()
        leaf = np.maximum(smooth(-a, 3, 7) * smooth(b, 6, 12), smooth(b, 26, 34))
        other = np.maximum.reduce([leaf, smooth(a, 8, 14), smooth(-a, 10, 14) * smooth(-b, 14, 20)])      # leaves, red chair, throw
        gone = np.maximum.reduce([0.97 * cut(q) for q in (white, strip, beam, posts, behind, pipe, board, glass)]) * (1 - other)
        gone = np.maximum(gone, 0.94 * cut(side * side_all) * smooth(L, 26, 36) * (1 - smooth(a, 4, 8)) * (1 - smooth(b, 4, 9)))
        gone = np.maximum(gone, 0.75 * cut(holder) * smooth(L, 58, 70) * smooth(-a, 1, 5) * (1 - smooth(np.hypot(a, b), 15, 21)))      # white porcelain, not the candle and flowers
        gone = np.maximum(gone, 0.95 * np.maximum(cut(curtain), cut(bar)) * (1 - smooth(a, 10, 16)))
        gone = np.maximum(gone, 0.92 * cut(pane))
        gone = np.maximum(gone, 0.92 * cut(rims) * smooth(-b, 1, 4))
        new[..., 1] -= gone * a; new[..., 2] -= gone * b
        brown, tone = 0.85 * cut(wood) * smooth(L, 4, 10) * (1 - gone), smooth(L, 5, 24)      # one brown for the door, not red below and brown above
        new[..., 1] += brown * (12 * tone - wa); new[..., 2] += brown * (18 * tone - wb)
        cloth = cut(sofa * (1 - side_all) * (1 - throw)) * smooth(-b, 1, 5) * smooth(-L, -52, -44) * (1 - smooth(-a, 4, 9))
        goal = np.clip(0.6 * L, 0, 17)                        # one calm navy, without purple
        new[..., 1] += cloth * 0.9 * (0.1 * goal - wa); new[..., 2] += cloth * 0.9 * (-goal - wb)
        cushion = cut(pillow) * smooth(L, 52, 60)
        new[..., 1:] *= (1 - 0.45 * cushion)[..., None]                # same light blue, without the window light on top
        art = cut(paint)
        new[..., 1:] -= art[..., None] * canvas
        skin = cut(chair) * smooth(L, 14, 24) * (np.arange(res.shape[1]) < 760 * k)
        new[..., 1] += skin * np.clip(9 - a, 0, None) * smooth(-b, -14, -8); new[..., 2] += skin * np.clip(17 - b, 0, None)      # blue and violet shine on the brown leather
        for _ in range(3):
            rgb = np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1)
            new[..., 0] += L0 - cv2.cvtColor(rgb, cv2.COLOR_BGR2LAB)[..., 0]
        out = np.clip(np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1) * 255 + rng.random(new.shape, dtype=np.float32), 0, 255).astype(np.uint8)
        on = np.maximum.reduce([gone, brown, cloth, cushion, art, skin])
        res[s] = np.where(on[..., None] > 0.01, out, res[s])
        mask[s] = np.maximum(mask[s], np.where(on > 0.01, on, 0))


def main():
    src = cv2.imread(str(HERE / "08_true.jpg"))
    h, w = src.shape[:2]
    mask = np.load(HERE / "room08_work/categories.npz")["correction"].astype(np.float32) / 255
    small, m = to_lab(cv2.resize(src, (W, H), interpolation=cv2.INTER_AREA)), cv2.resize(mask, (W, H), interpolation=cv2.INTER_AREA)
    inside = (m > 0.9).astype(np.float32)
    cast = np.zeros((H, W, 2), np.float32)
    for sigma in (12, 5, 2):                                  # the finest one that has enough of the surface around it
        weight = cv2.GaussianBlur(inside, (0, 0), sigma)
        low = cv2.GaussianBlur(small[..., 1:] * inside[..., None], (0, 0), sigma) / (weight[..., None] + 1e-6)
        cast = np.where(weight[..., None] > 0.05, low, cast)
    weight = cv2.GaussianBlur(inside, (0, 0), 0.8)            # narrow grey metal strips on the right: finer still
    low = cv2.GaussianBlur(small[..., 1:] * inside[..., None], (0, 0), 0.8) / (weight[..., None] + 1e-6)
    metal = (weight > 0.2) & (np.arange(W) > 1190)
    cast = np.where(metal[..., None], low, cast)
    cast = cv2.resize(cast.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
    mask[mask < 0.01] = 0
    rng, res = np.random.default_rng(0), src.copy()
    for y in range(0, h, 512):
        s = slice(y, y + 512)
        new = to_lab(src[s]); L0 = new[..., 0].copy()
        new[..., 1:] -= cast[s] * mask[s][..., None]
        for _ in range(3):                                    # keep L where the new colour does not fit into RGB
            rgb = np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1)
            new[..., 0] += L0 - cv2.cvtColor(rgb, cv2.COLOR_BGR2LAB)[..., 0]
        out = np.clip(np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR), 0, 1) * 255 + rng.random(new.shape, dtype=np.float32), 0, 255).astype(np.uint8)
        res[s] = np.where(mask[s][..., None] > 0, out, src[s])
    blue_light(res, mask, rng)
    furniture(res, mask, rng)
    whole_room(res, src, mask, rng)
    cv2.imwrite(str(HERE / "masks/08_correction_bw.jpg"), (cv2.resize(mask, (W, H), interpolation=cv2.INTER_AREA) * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 96])
    png = HERE / "final/08_final.png"                         # lossless: outside the mask exactly the original
    jpg = [cv2.IMWRITE_JPEG_QUALITY, 98, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda q: cv2.imwrite(str(q[0]), res, q[1]), [(png, [cv2.IMWRITE_PNG_COMPRESSION, 1]), (HERE / "08_final.jpg", jpg), (HERE / "final/08_final.jpg", jpg)]))
    out = mask == 0
    for file in (png, HERE / "final/08_final.jpg"):           # checked on the saved files
        d = cv2.absdiff(cv2.imread(str(file)), src).max(2)[out]
        print(f"{file.name}: outside the mask {out.sum()} pixels, changed {int((d > 0).sum())}, mean {d.mean():.3f}, max {d.max()} of 255")
    view = lambda q: cv2.resize(q, (W, H), interpolation=cv2.INTER_AREA)
    compare("08", view(src), view(res))
    k = w / W
    for name, (x0, y0, x1, y1) in {"deewar": (0, 240, 760, 640), "frame": (1290, 170, 1660, 400), "farsh": (690, 820, 1480, 1200), "table": (0, 780, 760, 1200), "kursi": (870, 770, 1210, 1100), "sofa": (400, 650, 860, 900), "board": (820, 780, 990, 870), "chhat": (280, 0, 780, 370), "khirki": (1120, 0, 1660, 1200)}.items():
        cut = [cv2.resize(q[round(y0 * k):round(y1 * k), round(x0 * k):round(x1 * k)], (1430, round(1430 * (y1 - y0) / (x1 - x0))), interpolation=cv2.INTER_AREA) for q in (src, res)]
        head = np.full((80, 2870, 3), 255, np.uint8)
        for text, x in (("BEFORE", 610), ("AFTER", 2070)):
            cv2.putText(head, text, (x, 56), cv2.FONT_HERSHEY_DUPLEX, 1.6, (30, 30, 30), 3, cv2.LINE_AA)
        cv2.imwrite(str(HERE / f"08_zoom_{name}.jpg"), np.vstack([head, np.hstack([cut[0], np.full((cut[0].shape[0], 10, 3), 255, np.uint8), cut[1]])]), [cv2.IMWRITE_JPEG_QUALITY, 95])


if __name__ == "__main__":
    main()
