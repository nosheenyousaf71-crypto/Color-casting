"""Living room, step 7 (on top of living_fixed_v6.png): natural light fall-off at the passage, last skirting, ceiling edge.

    python living_final7.py    # writes living_fixed_v7.png/.jpg, living_compare_v7.jpg, living_zoom_v7.jpg
"""
import cv2
import numpy as np
from PIL import Image

from living_fix import H, HERE, W, label, recolour, smooth
from living_glow import CEILING, EDGE, K, fill

SKIRT = [(1694.8, 882.5), (1699.8, 889.5), (1699.8, 905), (1717, 936.5), (1749.5, 993.5), (1759.5, 1008.5), (1782, 1050.3),
         (1758.4, 1044), (1749, 1042.8), (1695.2, 935)]
LEG = [(1716.3, 930), (1724.8, 940), (1724.8, 1050), (1716.3, 1050)]


def main():
    load = lambda n: np.asarray(Image.open(HERE / n).convert("RGB"))
    pil = Image.open(HERE / "living room.jpg")
    orig, prev = np.asarray(pil.convert("RGB")), load("living_fixed_v6.png")
    res = prev.copy()
    touched = np.zeros(prev.shape[:2], bool)
    to_lab = lambda x: cv2.cvtColor(x.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)

    def box(x0, y0, x1, y1):
        X0, Y0, X1, Y1 = (round(v * K) for v in (x0, y0, x1, y1))
        s = np.s_[Y0:Y1, X0:X1]
        yy, xx = np.mgrid[0:Y1 - Y0, 0:X1 - X0].astype(np.float32)
        return s, (Y1 - Y0, X1 - X0), (X0 / K, Y0 / K), xx / K + X0 / K, yy / K + Y0 / K

    def norm(c, m, sx, sy):
        b = lambda q: cv2.GaussianBlur(q, (0, 0), sigmaX=sx * K, sigmaY=sy * K)
        return b(c * m) / np.maximum(b(m), 1e-4)

    def put(s, m, da, db, dL):
        new = recolour(res[s], (m * da).astype(np.float32), (m * db).astype(np.float32), (m * dL).astype(np.float32))
        res[s] = np.where(m[..., None] > 0.005, new, res[s])
        touched[s] |= m > 0.005

    # 1 floor at the passage: even out the smudges and let the light fade over the first boards
    s, size, org, x, y = box(596, 708, 775, 830)
    lab = to_lab(res[s])
    wood = fill(EDGE, 0, K, size, org)
    edge = np.interp(x[0], *np.array(EDGE[1:8]).T).astype(np.float32)[None]     # y of the threshold per column
    depth = y - edge
    core = wood * (depth > 3.2)
    across = smooth(x, 606, 650) * (1 - smooth(x, 705, 762))
    fade = np.exp(-np.maximum(depth, 0) / 17) * (1 - smooth(depth, 50, 75))
    flat = [norm(lab[..., i], core, 14, 3) - norm(lab[..., i], core, 2.2, 2.2) for i in range(3)]
    near = (1 - smooth(depth, 14, 34)) * smooth(x, 612, 630) * (1 - smooth(x, 735, 747))
    rim = 1 - smooth(depth, 2.2, 4.0)                                        # blurred line itself: rebuilt from the wood below
    base = [norm(lab[..., i], core, 14, 3) - lab[..., i] for i in range(3)]
    d = [near * (flat[i] * (1 - rim) + base[i] * rim) for i in range(3)]
    d[0] = d[0] + 17 * across * fade
    d[1] = d[1] - 1.2 * across * fade
    m = cv2.GaussianBlur(wood, (0, 0), 0.35 * K)
    put(s, m, d[1], d[2], -d[0])

    # 2 skirting behind the small cabinet: same light grey as the others
    s, size, org, x, y = box(1688, 875, 1792, 1056)
    m = fill(SKIRT, 0.2 * K, K, size, org) * (1 - fill(LEG, 0.2 * K, K, size, org))
    lab, core = to_lab(res[s]), (m > 0.9).astype(np.float32)
    put(s, m, 0.85 * (0 - norm(lab[..., 1], core, 2, 2)), 0.85 * (2 - norm(lab[..., 2], core, 2, 2)), 0 * m)

    # 3 left edge of the ceiling: a part of its own light back, still neutral
    s, size, org, x, y = box(0, 0, 110, 275)
    m = fill(CEILING, 0.5 * K, K, size, org) * (1 - smooth(x, 60, 105)) * (1 - smooth(y, 235, 262))
    f = lambda q: cv2.GaussianBlur(to_lab(q[s])[..., 0], (0, 0), 2 * K)
    put(s, m, 0 * m, 0 * m, -0.4 * np.maximum(f(orig) - f(res), 0))

    exif = {"exif": pil.info["exif"]} if pil.info.get("exif") else {}
    Image.fromarray(res).save(HERE / "living_fixed_v7.png", compress_level=1)
    Image.fromarray(res).save(HERE / "living_fixed_v7.jpg", quality=98, subsampling=0, **exif)
    versions = ((orig, "Original"), (prev, "Previous"), (res, "New"))
    small = [cv2.resize(q, (W, H), interpolation=cv2.INTER_AREA) for q, _ in versions]
    Image.fromarray(np.hstack([label(small[0].copy(), "Original"), label(small[2].copy(), "New")])).save(HERE / "living_compare_v7.jpg", quality=93)
    rows = []
    for name, (a, b, c, e) in (("Passage", (580, 640, 820, 860)), ("Skirting right", (1660, 840, 1800, 1070)), ("Ceiling left", (0, 0, 420, 330))):
        rows.append(np.hstack([label(cv2.resize(q[round(b * K):round(e * K), round(a * K):round(c * K)],
                    (900, round(900 * (e - b) / (c - a))), interpolation=cv2.INTER_AREA), f"{name}: {t}") for q, t in versions]))
    Image.fromarray(np.vstack(rows)).save(HERE / "living_zoom_v7.jpg", quality=92)

    print("size", res.shape[1::-1], "changed outside the three areas:", int(((res != prev).any(-1) & ~touched).sum()))
    L0, L1 = (cv2.GaussianBlur(to_lab(q), (0, 0), 1.5) for q in (small[0], small[2]))
    for n, (a, b) in dict(ceiling=(400, 200), ceil_left=(15, 150), cove=(400, 377), wall=(870, 600), passage=(640, 560), beam=(1300, 220), shelf=(1060, 600),
                          blind=(1330, 560), radiator=(1400, 740), skirt1=(870, 795), skirt2=(1010, 800), skirt3=(1737, 1000), pier=(1750, 400),
                          cabinet=(300, 550), steel=(712, 691)).items():
        print(f"{n}: a/b {L0[b, a, 1:].round(1)} -> {L1[b, a, 1:].round(1)}")


if __name__ == "__main__":
    main()
