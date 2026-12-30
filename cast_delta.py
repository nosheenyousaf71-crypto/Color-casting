"""Remove a colour cast by subtracting the wide, blurred a/b light of each surface (LAB). For any photo that has a masks.npz.

- No pixel is set to a fixed colour: every pixel keeps its own difference, so grain, shine and reflections stay.
- L is never changed, except by even_light() in the places listed under "shadow" and "fabric" in floor.json and by --glare on the floor.
- Everything that is not wall, ceiling, shelf, stairs, frames, curtains, black or steel metal, or floor is outside the mask and is copied from the input.

    python cast_delta.py 03_true.jpg room03_work [--strength 1] [--lamp 0.8] [--shine 0.6] [--ref other.jpg]

Floor: only the wide light is moved towards the average colour of the whole floor, so it stays as warm as in the input.
--lamp is the share of the orange lamp light that is removed, --shine the share of the cold window light. An optional floor.json in the work folder
(polygons "area" and "not", 2353 x 1568 coordinates) adds floor the models missed, up to its real edges;
"keep"/"keep_not" are coloured parts to leave alone, "metal" are places where dark blue-tinted metal goes to neutral. "shadow", "fabric", "line", "leaf", "mute" and "clone" are retouches the user asked for, see even_light() and clone(). Writes 03_final.jpg, 03_overlay.jpg, 03_compare.jpg.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np

HERE = Path(__file__).parent
W, H = 2352, 1568                     # size of the masks
WHITE = ("wall", "ceiling", "shelf", "stairs")
GREY = ("curtain", "pole", "rail", "picture")   # curtains, lamp pole, steel rail, black print: colourless things
REACH = 40                            # px a surface may grow into places no mask claims


def step(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def to_lab(img):
    return cv2.cvtColor(img.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)


def surfaces(z, lab, extra=None):
    """Soft mask per surface at mask size; every separate piece of wall is its own surface because their casts differ."""
    L, a, b = (cv2.GaussianBlur(lab[..., i], (0, 0), 1) for i in range(3))
    c = np.hypot(a, b)
    base = {n: z[n] > 0 for n in WHITE if n in z.files}
    wall = base.pop("wall")
    n, lbl, st, _ = cv2.connectedComponentsWithStats(wall.astype(np.uint8))
    big = sorted((i for i in range(1, n) if st[i][4] > 1500), key=lambda i: -st[i][4])
    base.update({f"wall {j + 1} (x {st[i][0]}-{st[i][0] + st[i][2]})": lbl == i for j, i in enumerate(big)})
    base["floor"] = z["floor"] > 0
    skip = {"white", "floor", *WHITE}
    other = np.any([z[n] > 0 for n in z.files if n not in skip and not n.endswith("_alpha")], axis=0)
    plants = np.any([z[n] > 0 for n in ("plant", "palm") if n in z.files], axis=0)
    solid = np.any([z[n] > 0 for n in z.files if n not in skip | {"plant", "palm"} and not n.endswith("_alpha")], axis=0)
    gap = plants & ~solid & (L > 68) & (c < 18) & (b < 4)                              # wall seen between leaves
    other = cv2.dilate((other & ~gap).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if extra and "area" in extra:
        zone = np.zeros((H, W), np.uint8)
        for key, v in (("area", 1), ("not", 0)):
            for q in extra.get(key, []):
                cv2.fillPoly(zone, [np.array(q, np.int32)], v)
        missed = (zone > 0) & (L > 55) & (c < 22)                           # not the dark or coloured legs standing on it
        base = {n: m & ~missed for n, m in base.items()}
        base["floor"] |= missed
        other &= ~missed
    names = [n for n, m in base.items() if m.sum() > 2000]
    dist = np.array([cv2.distanceTransform((~base[n]).astype(np.uint8), cv2.DIST_L2, 5) for n in names])
    near = dist.argmin(0)
    floor = base["floor"].astype(np.uint8)
    closed = cv2.morphologyEx(floor, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (71, 71))) > 0   # floor between thin legs
    out = {}
    for i, n in enumerate(names):
        m = (near == i) & (dist[i] < REACH) & ~other
        like = np.maximum(step(b, 4, 10), closed * step(L, 55, 65)) if n == "floor" else (1 - step(c, 12, 18)) * step(L, 50, 60)
        like = np.where(base[n] & (n == "floor" or bool(extra and extra.get("trust"))), 1, like)   # "trust": the white masks are exact
        out[n] = cv2.GaussianBlur((m * like).astype(np.float32), (0, 0), 1.0) * ~other
    # frames, sills and other pale places that no mask claims; places inside the sofa group are left alone
    soft = np.any([z[n] > 0 for n in ("sofa", "teal", "blue", "yellow", "pinkish", "fur", "towels") if n in z.files], axis=0)
    soft = cv2.morphologyEx(soft.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (91, 91))) > 0
    done = np.max(list(out.values()), axis=0)
    rest = ~other & ~soft & (L > 50) & (c < np.where(b < 0, 24, 12))
    out["frames"] = cv2.GaussianBlur(rest.astype(np.float32), (0, 0), 1.0) * ~other * (1 - done)
    colour = np.any([z[n] > 0 for n in z.files if n not in skip | set(GREY) | {"plant", "palm"} and not n.endswith("_alpha")], axis=0)
    leaf = step(-a, 6, 10) * step(b, 0, 5)
    if extra:
        def area(key, minus=None):
            q = np.zeros((H, W), np.uint8)
            for k, v in ((key, 1), (minus, 0)):
                for poly in extra.get(k, []):
                    cv2.fillPoly(q, [np.array(poly, np.int32)], v)
            return cv2.GaussianBlur(q.astype(np.float32), (0, 0), 0.8)
        keep = area("keep", "keep_not")
        out = {n: m * (1 - keep) for n, m in out.items()}
        out["metal"] = area("metal") * (1 - step(L, 50, 62)) * step(-b, 0, 2)
        for n in GREY:   # no place may be corrected twice
            if n in z.files:
                out["metal"] = out["metal"] * (1 - cv2.GaussianBlur((z[n] > 0).astype(np.float32), (0, 0), 1.0))
    for n in GREY:
        if n in z.files:
            out[n] = cv2.GaussianBlur((z[n] > 0).astype(np.float32), (0, 0), 1.0) * (1 - leaf) * (~colour | (n == "pole"))
    return out


def even_light(lab, floor, extra, z, glare):
    """Extra change (L, a, b) and L gain for places where the user asked to remove a shadow or white glare. Only here L changes.
    Again only the wide, blurred light is moved; grain and board lines stay."""
    add = np.zeros((H, W, 3), np.float32)
    gain = np.ones((H, W), np.float32)
    def wide(m, s):
        k = np.maximum(cv2.GaussianBlur(m, (0, 0), s), 1e-3)
        return [cv2.GaussianBlur(lab[..., i] * m, (0, 0), s) / k for i in range(3)]
    def poly(q, soft):
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.array(q, np.int32)], 1)
        return cv2.GaussianBlur(m.astype(np.float32), (0, 0), soft)
    mean = lab[floor > 0.9].mean(0)
    if glare:
        w = wide(floor, 25)
        over = np.maximum(w[0] - 66, 0)
        on = floor * step(w[0], 66, 76)
        add[..., 0] -= floor * glare * over
        for i in (1, 2):
            add[..., i] += on * 0.8 * (mean[i] * (0.92 if i == 1 else 0.95) - w[i])
    for q in extra.get("shadow", []):
        m = floor * poly(q, 12) * (1 - step(lab[..., 0], 60, 72))      # not the pale edge of the thing above
        w = wide(floor, 8)
        dark = np.maximum(58 - w[0], 0)
        add[..., 0] += m * 0.88 * dark
        gain += m * (np.clip((w[0] + 0.88 * dark) / np.maximum(w[0], 5), 1, 1.6) - 1)
        for i, goal in ((1, 13), (2, 28)):
            add[..., i] += m * 0.85 * (goal - w[i])
    cur = lab + add
    cur[..., 0] += (gain - 1) * (lab[..., 0] - cv2.GaussianBlur(lab[..., 0], (0, 0), 8))
    start = cur.copy()
    green = (cv2.GaussianBlur(cur[..., 1], (0, 0), 1) < -3) & (cv2.GaussianBlur(cur[..., 2], (0, 0), 1) > 5)
    things = np.any([z[n] > 0 for n in ("pole", "yellow", "fur", "pinkish", "towels", "teal", "blue") if n in z.files], axis=0)
    for q in extra.get("fabric", []):       # wide light of a place moves to a goal; "over": also where the floor mask claims it
        no = green | (cur[..., 1] > 20) | (cur[..., 2] > 26) if q.get("nored") else green if q.get("all") else green | things
        if q.get("dark"):
            no = no | (cur[..., 0] > 52)
        m = poly(q["area"], 1 if q["sigma"] > 1.5 else 0.6) * (1 if q.get("over") else 1 - floor)
        if "in" in q:
            m = poly(q["area"], 1) * cv2.GaussianBlur((z[q["in"]] > 0).astype(np.float32), (0, 0), 0.8)
        if "not" in q:
            m = m * (1 - poly(q["not"], 0.6))
        m = m * (1 - cv2.GaussianBlur(cv2.dilate(no.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 0.8))
        k = np.maximum(cv2.GaussianBlur(m, (0, 0), q["sigma"]), 1e-3)
        for i in range(3):
            if q["share"][i]:
                cur[..., i] += m * q["share"][i] * (q["goal"][i] - cv2.GaussianBlur(cur[..., i] * m, (0, 0), q["sigma"]) / k)
    for x0, y0, x1, y1 in extra.get("line", []):    # dark orange joint between window frame and floor: takes the floor colour just below
        for x in range(x0, x1):
            y = int(round(y0 + (y1 - y0) * (x - x0) / (x1 - x0)))
            goal = np.median(cur[y + 5:y + 10, x], 0)
            if goal[0] > 58 and goal[1] < 20 and goal[2] > 9:                       # not the legs that cross it
                cur[y - 2:y + 5, x] = goal
    for q in extra.get("rows", []):         # pale glow on the floor beside the sofa: every row takes the clean floor colour left of it
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.round(np.array(q) * 16).astype(np.int32)], 1, shift=4)
        ys = np.flatnonzero(m.any(1))
        xs = [int(np.argmax(m[y])) for y in ys]
        goal = np.array([np.median(cur[y, x - 5:x], 0) for y, x in zip(ys, xs)], np.float32)[:, None]
        goal = cv2.blur(goal, (1, 11))
        for y, g in zip(ys, goal[:, 0]):
            cur[y][m[y] > 0] = g
    if extra.get("leaf"):                   # leaves: orange lamp spots and blue window sheen go to the plant's own green
        L, a, b = (cv2.GaussianBlur(cur[..., i], (0, 0), 1.5) for i in range(3))
        leaf = (z["plant"] > 0) & ~things & ~((L > 74) & (np.hypot(a, b) < 9))
        leaf = cv2.erode(leaf.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
        leaf = cv2.GaussianBlur(leaf, (0, 0), 1.0) * step(L, 25, 38)
        warm = leaf * step(b, 28, 38) * step(a, -20, -6)
        cold = leaf * (1 - step(b, 10, 24)) * step(-a, 5, 10)
        cur[..., 1] += warm * 0.85 * (-24 - a) + cold * 0.6 * np.minimum(-14 - a, 0)
        cur[..., 2] += cold * 0.7 * np.maximum(20 - b, 0)
    if extra.get("red"):                    # red chair: its shadows are brown-black and its light parts pink; both go to the red of the cloth
        m = cv2.GaussianBlur((z[extra["red"]] > 0).astype(np.float32), (0, 0), 0.8)
        k = np.maximum(cv2.GaussianBlur(m, (0, 0), 6), 1e-3)
        w = [cv2.GaussianBlur(cur[..., i] * m, (0, 0), 6) / k for i in range(3)]
        dark = np.maximum(34 - w[0], 0)
        cur[..., 0] += m * 0.6 * dark
        level = w[0] + 0.6 * dark
        cur[..., 1] += m * 0.85 * np.maximum(np.minimum(1.75 * level, 58) - w[1], 0)
        cur[..., 2] += m * 0.8 * (np.minimum(0.55 * level, 20) - w[2])
    add += cur - start
    mute = np.zeros((H, W), np.float32)     # share of colour that is taken out of every pixel: black cloth lit orange and blue
    for n in extra.get("mute", []):
        s = 9 if n == "shade" else 3
        m = cv2.dilate((z[n] > 0).astype(np.uint8), np.ones((s, s), np.uint8)).astype(np.float32)
        mute = np.maximum(mute, 0.95 * cv2.GaussianBlur(m, (0, 0), 0.8) * (1 - step(cv2.GaussianBlur(lab[..., 0], (0, 0), 0.8), 52, 62) * step(lab[..., 2], -2, 6)))
    for n in extra.get("neutral", []):      # grey cloth
        mute = np.maximum(mute, extra.get("neutral_share", {}).get(n, 0.93) * cv2.GaussianBlur((z[n] > 0).astype(np.float32), (0, 0), 0.8))
    return add, gain, mute


def clone(new, floor, extra):
    """Floor that is black in the photo holds no wood any more. It is filled from the same board further on:
    all boards run to one vanishing point, so scaling around it keeps the board lines in place."""
    h, w = new.shape[:2]
    k = w / W
    dark = cv2.resize(new[..., 0], (W, H), interpolation=cv2.INTER_AREA) < 62
    near = cv2.dilate((floor > 0.5).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    ground = np.maximum(np.clip(floor * 1.5, 0, 1), cv2.GaussianBlur((dark & near).astype(np.float32), (0, 0), 0.7))
    for q in extra.get("clone", []):
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.round(np.array(q["area"]) * 16).astype(np.int32)], 1, shift=4)
        m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.6 if q.get("free") else 1.5) * (q.get("share", 1) if q.get("free") else ground)
        x0, y0, bw, bh = cv2.boundingRect((m > 0.004).astype(np.uint8))
        X0, Y0, X1, Y1 = (int(v * k) for v in (x0, y0, x0 + bw, y0 + bh))
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)[Y0:Y1, X0:X1, None]
        yy, xx = np.mgrid[Y0:Y1, X0:X1].astype(np.float32)
        vx, vy = (v * k for v in extra["vanish"])
        src = cv2.remap(new, vx + (xx - vx) * q["scale"] - q.get("left", 0) * k, vy + (yy - vy) * q["scale"] - q.get("up", 0) * k, cv2.INTER_LINEAR)
        new[Y0:Y1, X0:X1] += m * (src - new[Y0:Y1, X0:X1])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("photo"); p.add_argument("work")
    p.add_argument("--ref")
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--lamp", type=float, default=0.8)
    p.add_argument("--shine", type=float, default=0.6)
    p.add_argument("--glare", type=float, default=0.0, help="share of the white window glare on the floor that is evened out, also in L")
    p.add_argument("--warm", action="store_true", help="add one constant a/b to the floor so that its average is that of the input")
    p.add_argument("--lock", action="store_true", help="shade, sofa, cushions, chair, window and leaves are copied from the input pixel by pixel")
    o = p.parse_args()
    name = o.photo.split("_")[0]
    img = cv2.imread(str(HERE / o.photo))
    h, w = img.shape[:2]
    small = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    lab = to_lab(small)
    extra = Path(o.work) / "floor.json"
    extra = json.loads(extra.read_text()) if extra.exists() else {}
    z = np.load(Path(o.work) / "masks.npz")
    masks = surfaces(z, lab, extra)

    shift = np.zeros((H, W, 2), np.float32)
    print(f"strength {o.strength:.0%}; light that is subtracted:")
    for n, m in masks.items():
        if n == "floor":
            g = lambda q: cv2.GaussianBlur(q, (0, 0), 25)
            wl, wa, wb = (g(lab[..., i] * m) / np.maximum(g(m), 1e-3) for i in range(3))
            mean = lab[m > 0.9].mean(0)
            # shine and deep shadow naturally carry less colour than the wood between them
            part = np.interp(wl, [0, 15, 45, 70, 88, 100], [0, 0.4, 1, 1, 0.45, 0.15]).astype(np.float32)
            for i, (q, goal) in enumerate(((wa, mean[1]), (wb, mean[2]))):
                diff = q - goal * part
                shift[..., i] += m * np.where(diff > 0, o.lamp, o.shine) * diff
                if o.warm:
                    lost = shift[..., i][m > 0.9].mean()
                    shift[..., i] -= m * lost
                    print(f"  floor: constant {'ab'[i]} {lost:+.2f} added")
            print(f"  floor: average a {mean[1]:.1f} b {mean[2]:.1f}, lamp light -{o.lamp:.0%}, window light -{o.shine:.0%}")
            continue
        # white and grey surfaces: their wide light goes to neutral
        delta = (lab[..., 1:] * m[..., None]).sum((0, 1)) / max(m.sum(), 1)
        g = lambda q: cv2.GaussianBlur(q, (0, 0), 1.2 if n in ("pole", "metal") else 5 if n in GREY else extra.get("white_sigma", 10))
        k = np.maximum(g(m), 1e-3)
        for i in (0, 1):
            shift[..., i] += o.strength * m * g(lab[..., i + 1] * m) / k
        print(f"  {n:22s} average cast a {delta[0]:+.1f} b {delta[1]:+.1f}")

    full = cv2.resize(shift, (w, h), interpolation=cv2.INTER_LINEAR)
    new = to_lab(img)
    new[..., 1:] -= full
    lab2 = lab.copy()
    lab2[..., 1:] -= shift
    add, gain, mute = even_light(lab2, masks["floor"], extra, z, o.glare)
    up = lambda q: cv2.resize(q, (w, h), interpolation=cv2.INTER_LINEAR)
    new[..., 0] += up(gain - 1) * (new[..., 0] - up(cv2.GaussianBlur(lab[..., 0], (0, 0), 8)))
    full = np.maximum(np.abs(full).max(2), np.abs(up(add)).max(2))[..., None]
    new += up(add)
    new[..., 1:] *= 1 - up(mute)[..., None]
    if extra.get("calm"):                   # leaves: neon green and red to a natural one, the part of the chroma above 26 is cut
        m = up(cv2.GaussianBlur((z[extra["calm"]] > 0).astype(np.float32), (0, 0), 0.8))
        c = np.hypot(cv2.GaussianBlur(new[..., 1], (0, 0), 1), cv2.GaussianBlur(new[..., 2], (0, 0), 1))
        new[..., 1:] *= (1 - m * np.clip(0.35 * (1 - 26 / np.maximum(c, 1e-3)), 0, 1))[..., None]
        full = np.maximum(full, m[..., None])
    before = new.copy()
    for q in extra.get("even", []):         # orange and grey-green stripes that the camera made in ribbed cloth: colour per pixel, L stays
        m = np.zeros((H, W), np.uint8)
        for key, v in (("area", 1), ("not", 0)):
            if key in q:
                cv2.fillPoly(m, [np.round(np.array(q[key]) * 16).astype(np.int32)], v, shift=4)
        m = up(cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.6))
        wide_l = cv2.GaussianBlur(new[..., 0], (0, 0), 3)
        if "max" in q:
            m = m * (1 - step(wide_l, q["max"], q["max"] + 6))
        if "min" in q:
            m = m * step(wide_l, q["min"], q["min"] + 6)
        for i in (0, 1):
            new[..., i + 1] += m * q["share"] * (q["color"][i] - new[..., i + 1])
    clone(new, masks["floor"], extra)
    full = np.maximum(np.maximum(full, up(mute)[..., None]), np.abs(new - before).max(2, keepdims=True))
    # random instead of fixed rounding: an offset below one 8 bit level would otherwise come out wrong on flat walls
    noise = np.random.default_rng(0).random(img.shape, dtype=np.float32)
    out = np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR) * 255 + noise, 0, 255).astype(np.uint8)
    out = np.where(full > 0.02, out, img)
    if o.lock:
        safe = np.any([z[n] > 0 for n in ("shade", "sofa", "teal", "blue", "yellow", "pinkish", "fur", "towels", "chair", "window") if n in z.files and n not in extra.get("unlock", [])], axis=0)
        leaf = np.any([z[n] > 0 for n in ("plant", "palm") if n in z.files], axis=0) & (not extra.get("leaf")) & (not extra.get("calm")) & (lab[..., 1] < -6) & (lab[..., 2] > 6)
        pole = cv2.dilate(np.any([z[n] > 0 for n in GREY if n in z.files], axis=0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        safe = cv2.resize(((safe | leaf) & ~pole).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)[..., None] > 0
        out = np.where(safe, img, out)
    path = HERE / f"{name}_final.jpg"
    cv2.imwrite(str(path), out, [cv2.IMWRITE_JPEG_QUALITY, 98, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])

    # table, measured on the saved file
    new = to_lab(cv2.resize(cv2.imread(str(path)), (W, H), interpolation=cv2.INTER_AREA))
    ref = to_lab(cv2.resize(cv2.imread(o.ref), (W, H), interpolation=cv2.INTER_AREA)) if o.ref else None
    used = np.max(list(masks.values()), axis=0)
    rows = {n: m > 0.9 for n, m in masks.items() if (m > 0.9).mean() > 0.01}
    bright = cv2.GaussianBlur(lab[..., 0], (0, 0), 25)
    warm = cv2.GaussianBlur(lab[..., 2], (0, 0), 25)
    rows["floor, window shine"] = rows["floor"] & (bright > 80)
    rows["floor, lamp side"] = rows["floor"] & (warm > 35)
    rows["not in mask"] = cv2.dilate((used > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) == 0
    f = lambda q: "/".join(f"{v:6.1f}" for v in q)
    print(f"{'':22s} {'input L/a/b':22s} {'final L/a/b':22s} {'difference':22s} {'reference':22s}")
    for n, m in rows.items():
        if not m.any():
            continue
        A, B = lab[m].mean(0), new[m].mean(0)
        print(f"{n:22s} {f(A)}   {f(B)}   {f(B - A)}   {f(ref[m].mean(0)) if ref is not None else ''}")
    m = rows["floor"]
    hp = lambda q: q - cv2.GaussianBlur(q, (0, 0), 6)
    for i, t in enumerate("Lab"):
        print(f"floor detail {t}: input vs final correlation {np.corrcoef(hp(lab[..., i])[m], hp(new[..., i])[m])[0, 1]:.4f}, spread {hp(lab[..., i])[m].std():.2f} -> {hp(new[..., i])[m].std():.2f}")

    size = (1500, 1000)
    shots = [(o.photo, img)] + ([(Path(o.ref).name, cv2.imread(o.ref))] if o.ref else []) + [(path.name, out)]
    tiles = []
    for t, q in shots:
        q = cv2.resize(q, size, interpolation=cv2.INTER_AREA)
        cv2.rectangle(q, (14, 14), (30 + 17 * len(t), 58), (40, 40, 40), -1)
        cv2.putText(q, t, (24, 45), 0, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
        tiles += [q, np.full((size[1], 10, 3), 255, np.uint8)]
    cv2.imwrite(str(HERE / f"{name}_compare.jpg"), np.hstack(tiles[:-1]), [cv2.IMWRITE_JPEG_QUALITY, 93])
    over = small * 0.55
    for m, v in zip(masks.values(), ((255, 255, 0), (255, 120, 0), (200, 0, 160), (0, 200, 0), (0, 200, 255), (0, 100, 255)) * 4):
        over += 0.45 * m[..., None] * np.array(v)
    cv2.imwrite(str(HERE / f"{name}_overlay.jpg"), over.clip(0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 92])


if __name__ == "__main__":
    main()
