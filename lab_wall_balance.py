"""Reduce a yellow cast on walls and ceilings only, in LAB space, using a SegFormer mask.

    python lab_wall_balance.py            # reads "room 1.jpg" and "room 2.jpg"
    python lab_wall_balance.py --mode b   # reduce only the b (yellow-blue) channel
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

MODEL = "nvidia/segformer-b2-finetuned-ade-512-512"
MASK_WIDTH = 1536
REF_WIDTH = 2576  # the polygons below are in coordinates of a 2576 px wide image

# Settings tuned by hand for each photo.
# sun:     L range over which the correction fades out (sunlit or blown areas stay as they are)
# exclude: areas SegFormer wrongly labels "wall"
# wood:    also keep reddish or dark wood out of the mask
ROOMS = {
    1: {
        "sun": (76, 88),
        "wood": True,
        "exclude": [
            # hanging cloth
            [(200, 0), (215, 150), (240, 270), (290, 390), (325, 480), (350, 600), (385, 740),
             (413, 873), (560, 820), (610, 788), (700, 775), (850, 745), (1000, 712), (1200, 690),
             (1390, 683), (1600, 688), (1760, 715), (1890, 752), (1943, 806), (1948, 770),
             (1925, 650), (1880, 540), (1800, 430), (1720, 335), (1670, 230), (1645, 110), (1635, 0)],
            # dark curtain at the left edge
            [(0, 0), (127, 0), (137, 1449), (0, 1449)],
        ],
    },
    2: {"sun": (95, 99), "wood": False, "exclude": []},
}


def smoothstep(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def to_lab(rgb):
    return cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)


def guided_filter(guide, p, r, eps):
    """Snap the soft mask p to the edges of the guide image."""
    def box(x):
        return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1))
    mean_g, mean_p = box(guide), box(p)
    a = (box(guide * p) - mean_g * mean_p) / (box(guide * guide) - mean_g * mean_g + eps)
    return box(a) * guide + box(mean_p - a * mean_g)


def wall_probability(im, processor, model):
    """Wall + ceiling probability, averaged over two input scales."""
    w, h = MASK_WIDTH, round(MASK_WIDTH * im.height / im.width)
    small = im.resize((w, h), Image.LANCZOS)
    ids = [k for k, v in model.config.id2label.items() if v in ("wall", "ceiling")]
    total = 0
    for sw in (640, 1024):
        size = {"height": round(sw * h / w / 32) * 32, "width": sw}
        x = processor(images=small, size=size, return_tensors="pt")
        with torch.inference_mode():
            logits = model(**x).logits
        total = total + torch.nn.functional.interpolate(logits, (h, w), mode="bilinear").softmax(1)[0]
    return (total / 2)[ids].sum(0).numpy().astype(np.float32)


def excluded_area(small, polygons):
    """Refine hand-drawn polygons to the real object edges with GrabCut."""
    h, w = small.shape[:2]
    poly = np.zeros((h, w), np.uint8)
    for pts in polygons:
        cv2.fillPoly(poly, [np.round(np.array(pts) * (w / REF_WIDTH)).astype(np.int32)], 1)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    gc = np.where(poly, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    gc[cv2.erode(poly, ker, borderValue=1) == 1] = cv2.GC_FGD
    gc[cv2.dilate(poly, ker) == 0] = cv2.GC_BGD
    cv2.grabCut(small[..., ::-1].copy(), gc, None, np.zeros((1, 65)), np.zeros((1, 65)), 3,
                cv2.GC_INIT_WITH_MASK)
    return cv2.medianBlur(((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8), 7)


def build_mask(full, prob, cfg):
    """Per-pixel correction weight (0..1) at full resolution."""
    h, w = prob.shape
    small = cv2.resize(full, (w, h), interpolation=cv2.INTER_AREA)
    m = smoothstep(prob, 0.35, 0.75).astype(np.float32)
    if cfg["exclude"]:
        m *= 1 - excluded_area(small, cfg["exclude"])
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    m = np.clip(guided_filter(gray, m, 4, 1e-4), 0, 1)

    lab = to_lab(small)
    m *= 1 - smoothstep(cv2.GaussianBlur(lab, (0, 0), 3)[..., 0], *cfg["sun"])
    if cfg["wood"]:
        wood = np.maximum(smoothstep(lab[..., 1], 26, 32), 1 - smoothstep(lab[..., 0], 36, 46))
        m *= 1 - cv2.dilate(wood.astype(np.float32), np.ones((3, 3)))
    m[m < 0.02] = 0
    return cv2.resize(m.astype(np.float32), full.shape[1::-1], interpolation=cv2.INTER_LINEAR)


def correct(full, mask, strength, mode):
    """Pull yellow (b > 0), and in "ab" mode red (a > 0), towards neutral. L is unchanged."""
    out = full.copy()
    for y in range(0, full.shape[0], 512):  # strips keep memory use low
        src, m = full[y:y + 512], mask[y:y + 512]
        lab = to_lab(src)
        for ch in ((1, 2) if mode == "ab" else (2,)):
            lab[..., ch] -= strength * m * np.maximum(lab[..., ch], 0)
        rgb = np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB) * 255 + 0.5, 0, 255).astype(np.uint8)
        out[y:y + 512] = np.where(m[..., None] > 0, rgb, src)
    return out


def tile(rgb, text, width=1600):
    h = round(width * rgb.shape[0] / rgb.shape[1])
    im = Image.fromarray(cv2.resize(rgb, (width, h), interpolation=cv2.INTER_AREA))
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 410, 62), fill="black")
    d.text((14, 8), text, fill="white", font_size=36)
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=Path("."), help='folder with "room N.jpg"')
    ap.add_argument("--out", type=Path, default=Path("."))
    ap.add_argument("--rooms", nargs="+", type=int, default=sorted(ROOMS), choices=sorted(ROOMS))
    ap.add_argument("--strength", nargs="+", type=float, default=[0.3, 0.5])
    ap.add_argument("--mode", choices=("ab", "b"), default="ab")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    processor = AutoImageProcessor.from_pretrained(MODEL)
    model = SegformerForSemanticSegmentation.from_pretrained(MODEL).eval()
    tag, label = ("lab_ab", "LAB a+b") if args.mode == "ab" else ("lab", "LAB b")

    rows = []
    for i in args.rooms:
        im = Image.open(args.src / f"room {i}.jpg")
        exif = {"exif": im.info["exif"]} if im.info.get("exif") else {}
        im = im.convert("RGB")
        full = np.asarray(im)
        mask = build_mask(full, wall_probability(im, processor, model), ROOMS[i])
        row = [tile(full, f"Room {i}: Original")]
        for s in args.strength:
            res = correct(full, mask, s, args.mode)
            name = f"room{i}_{tag}_s{round(s * 10):02d}.jpg"
            Image.fromarray(res).save(args.out / name, quality=95, subsampling=0, **exif)
            row.append(tile(res, f"Room {i}: {label}, {s}"))
            print(name)
        rows.append(np.hstack(row))
    Image.fromarray(np.vstack(rows)).save(args.out / f"{tag}_compare.jpg", quality=93)


if __name__ == "__main__":
    main()
