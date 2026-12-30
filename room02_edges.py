"""Steps 2 and 3: HQ-SAM (tiny) sharpens the SegFormer masks, ViTMatte (small) softens the edges.

    python room02_edges.py <work folder>
"""
import gc, sys, time
from pathlib import Path
import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from segment_anything_hq import SamPredictor, sam_model_registry
from transformers import VitMatteForImageMatting

W, H = 2352, 1568
# box prompts for things SegFormer missed or mixed up
EXTRA = dict(picture=[(0, 838, 480, 1190)], bench=[(826, 965, 1620, 1222)], lamp=[(225, 458, 622, 650), (236, 1335, 594, 1528), (443, 565, 476, 1400)],
             cabinet=[(2028, 880, 2160, 1360)])


def free():
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()


def points(m, n):
    """n points deep inside mask m."""
    dist, out = cv2.distanceTransform(np.pad(m.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1], []
    for _ in range(n):
        _, v, _, (x, y) = cv2.minMaxLoc(dist)
        if v < 4:
            break
        out.append((x, y))
        cv2.circle(dist, (x, y), int(max(v * 1.2, 40)), 0, -1)
    return out


def main():
    work = Path(sys.argv[1])
    bgr = cv2.resize(cv2.imread(str(Path(__file__).parent / "02_true.jpg")), (W, H), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    lab = cv2.cvtColor(bgr.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    z, disp = np.load(work / "seg.npz"), np.load(work / "disp.npy")
    disp = (disp - disp.min()) / np.ptp(disp)
    seg = {g: z[g] > 128 for g in ("wall", "ceiling", "floor", "window", "sofa", "lamp", "plant", "stairs")}
    # the staircase is the only near, colourless thing on the right: depth finds it
    right = np.zeros((H, W), bool); right[:, 1945:] = True
    near = right & (disp > 0.45) & (chroma < 14)
    seg["stairs"] = cv2.morphologyEx(near.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)) > 0
    seg["wall"] &= ~right
    seg["ceiling"] &= ~seg["stairs"]

    # HQ-SAM
    t = time.time(); free()
    sam = SamPredictor(sam_model_registry["vit_tiny"](checkpoint=hf_hub_download("lkeab/hq-sam", "sam_hq_vit_tiny.pth")).cuda().eval())
    masks = {}
    with torch.inference_mode(), torch.autocast("cuda", torch.float16):
        sam.set_image(rgb)

        def ask(box, pos=(), neg=()):
            p = np.array(list(pos) + list(neg), np.float32) if len(pos) else None
            lb = np.array([1] * len(pos) + [0] * len(neg)) if len(pos) else None
            m, s, _ = sam.predict(point_coords=p, point_labels=lb, box=np.array(box, np.float32), multimask_output=False, hq_token_only=False)
            return m[0].astype(bool), float(s[0])

        for g, m in seg.items():
            if g == "stairs":
                masks[g] = m
                continue
            out = np.zeros((H, W), bool)
            n, lbl, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
            for i in range(1, n):
                x, y, w, h, area = st[i]
                if area < 4000:
                    continue
                part = lbl == i
                others = np.zeros((H, W), bool)
                for o, q in seg.items():
                    if o != g:
                        others |= q
                others[:y] = others[y + h:] = False; others[:, :x] = others[:, x + w:] = False
                r, score = ask((x, y, x + w, y + h), points(part, 6), points(others, 4))
                iou = (r & part).sum() / max((r | part).sum(), 1)
                print(f"{g:8s} box {x, y, x + w, y + h} score {score:.2f} IoU with SegFormer {iou:.2f}", "" if iou > 0.6 else "-> SegFormer kept")
                out |= r if iou > 0.6 else part
            masks[g] = out
        for g, boxes in EXTRA.items():
            for b in boxes:
                r, score = ask(b)
                print(f"{g:8s} box {b} score {score:.2f} area {r.mean():.3f}")
                masks[g] = masks.get(g, np.zeros((H, W), bool)) | r
    print(f"HQ-SAM {time.time() - t:.1f}s peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MB")
    del sam; free()

    keep = masks["sofa"] & ~masks["picture"] | masks["lamp"] | masks["plant"] | masks["picture"] | masks["bench"] | masks["cabinet"]
    keep &= ~masks["stairs"]
    masks["sofa"] &= ~masks["picture"]
    masks["floor"] &= ~keep & ~masks["stairs"]
    masks["white"] = (masks["wall"] | masks["ceiling"] | masks["stairs"]) & ~keep & ~masks["floor"] & ~(masks["window"] & ~masks["stairs"])

    # ViTMatte
    t = time.time()
    vit = VitMatteForImageMatting.from_pretrained("hustvl/vitmatte-small-composition-1k", dtype=torch.float16).cuda().eval()
    mw, mh = 1536, 1024
    small = cv2.resize(rgb, (mw, mh), interpolation=cv2.INTER_AREA).astype(np.float32) / 127.5 - 1
    k = np.ones((3, 3), np.uint8)
    for g in ("white", "floor"):
        m = cv2.resize(masks[g].astype(np.uint8), (mw, mh), interpolation=cv2.INTER_AREA)
        tri = np.full((mh, mw), 0.5, np.float32)
        tri[cv2.erode(m, k, iterations=4, borderValue=1) > 0] = 1
        tri[cv2.dilate(m, k, iterations=4) == 0] = 0
        x = torch.from_numpy(np.dstack([small, tri]).transpose(2, 0, 1))[None].cuda().half()
        with torch.inference_mode():
            a = vit(pixel_values=x).alphas[0, 0].float().cpu().numpy()[:mh, :mw]
        print(g, "alpha finite", bool(np.isfinite(a).all()), "unknown share", round(float((tri == 0.5).mean()), 3))
        a = np.where(tri == 0.5, a, tri)
        masks[g + "_alpha"] = (cv2.resize(a, (W, H), interpolation=cv2.INTER_LINEAR).clip(0, 1) * 255).astype(np.uint8)
    print(f"ViTMatte {time.time() - t:.1f}s peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MB")
    np.savez(work / "masks.npz", **masks)


if __name__ == "__main__":
    main()
