"""02_true.jpg: neutralise the blue/orange cast on white surfaces only.

    python room02_fix.py    # writes 02_fixed.jpg
"""
import sys
from pathlib import Path
import cv2
import numpy as np

HERE = Path(__file__).parent
STRENGTH, LIFT = 0.93, 4.0          # share of the cast removed; lightness added to whites

# polygons in 2353 x 1568 coordinates
WHITE = [
    [(0, 0), (2353, 0), (2353, 485), (2028, 497), (1945, 508), (1240, 598), (1226, 604), (1226, 975), (870, 985),
     (870, 1050), (690, 1096), (545, 1134), (528, 1137), (487, 1115), (478, 840), (0, 855)],          # ceiling, walls
    [(1948, 380), (2028, 380), (2030, 1568), (1950, 1568)],                                              # post
    [(2028, 628), (2353, 598), (2353, 652), (2028, 668)], [(2028, 815), (2353, 817), (2353, 867), (2028, 850)],
    [(2000, 1006), (2030, 1002), (2353, 1060), (2353, 1137), (2005, 1045)],
    [(1988, 1198), (2030, 1200), (2353, 1337), (2353, 1488), (1992, 1228)],
    [(1970, 1385), (2035, 1398), (2225, 1568), (2030, 1568)], [(2080, 1435), (2353, 1515), (2353, 1568), (2225, 1568)],
    [(1750, 1568), (1950, 1475), (1950, 1568)], [(2328, 477), (2353, 477), (2353, 600), (2328, 600)],
]
KEEP = [
    [(222, 490), (300, 486), (440, 495), (512, 520), (512, 650), (400, 652), (222, 632)],                # lamp shade
    [(909, 776), (1005, 776), (1005, 850), (909, 850)],                                                 # paper screen
    [(925, 926), (1230, 918), (1230, 990), (925, 990)],                                                 # pots
]


def step(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def whites(img):
    """Return the corrected image and the mask that was used."""
    h, w = img.shape[:2]
    k = w / 2353

    def fill(polys):
        m = np.zeros((h, w), np.uint8)
        for p in polys:
            cv2.fillPoly(m, [np.round(np.array(p) * k).astype(np.int32)], 255)
        return cv2.GaussianBlur(m, (0, 0), 0.7 * k).astype(np.float32) / 255

    lab = cv2.cvtColor(img.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    L, a, b = (cv2.GaussianBlur(lab[..., i], (0, 0), 1.2) for i in range(3))
    c = np.hypot(a, b)
    warm = step(b, -2, 2)                                    # whites may be bluer than they are orange
    gate = (1 - step(c, 14, 22)) * (1 - warm) + (1 - step(c, 9, 17)) * warm
    area = fill(WHITE) * (1 - fill(KEEP) * step(b, -2.5, 0))   # blue wall next to the kept objects is still corrected
    m = area * gate * step(L, 42, 60) * (1 - step(-a, 5, 9))   # not wood, dark metal or leaves
    m[m < 0.01] = 0

    new = lab.copy()
    new[..., 1] *= 1 - STRENGTH * m
    new[..., 2] *= 1 - STRENGTH * m
    new[..., 0] += LIFT * m * np.clip((98 - lab[..., 0]) / 12, 0, 1)
    out = np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2BGR) * 255 + 0.5, 0, 255).astype(np.uint8)
    return np.where(m[..., None] > 0, out, img), m


def main():
    out, m = whites(cv2.imread(str(HERE / "02_true.jpg")))
    cv2.imwrite(str(HERE / "02_fixed.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 96, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
    if len(sys.argv) > 1:
        cv2.imwrite(sys.argv[1], cv2.resize((m * 255).astype(np.uint8), (2353, 1568), interpolation=cv2.INTER_AREA))


if __name__ == "__main__":
    main()
