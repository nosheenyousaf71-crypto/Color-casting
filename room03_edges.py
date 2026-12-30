"""Photo 03: HQ-SAM (tiny) masks per object from hand-placed boxes plus SegFormer, ViTMatte (small) for the soft edges.

    python room03_edges.py <work folder>    # needs seg.npz from room02_seg_depth.py <work folder> 03_true.jpg
"""
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from segment_anything_hq import SamPredictor, sam_model_registry
from transformers import VitMatteForImageMatting
from room02_edges import free, points

W, H = 2352, 1568
# object: [(box, points on it, points beside it)]
ASK = dict(
    shade=[((1806, 336, 2232, 604), [(1900, 480), (2150, 420), (2000, 570)], [])],
    pole=[((1405, 172, 2078, 1568), [(1594, 700), (1594, 1100), (1594, 1400), (1750, 487), (2057, 300)], [(1700, 300), (1900, 560), (1500, 800), (1700, 1200)])],
    stones=[((1474, 1470, 1712, 1568), [(1640, 1520), (1500, 1500), (1560, 1550)], [])],
    tv=[((710, 792, 897, 985), [(800, 830), (800, 930)], [])],
    chair=[((1122, 890, 1305, 1030), [(1215, 910), (1290, 980), (1135, 950)], [])],
    table=[((1108, 972, 1296, 1082), [(1210, 990), (1125, 1015)], [])],
    sofa=[((1092, 878, 2145, 1382), [(1300, 1220), (1300, 1310), (1850, 1200), (1450, 980), (1640, 920)], [(1594, 1000), (1000, 1300)])],
    towels=[((1130, 1058, 1312, 1180), [(1220, 1100), (1220, 1165)], [])],
    yellow=[((1638, 944, 1820, 1034), [(1720, 1000)], [])],
    teal=[((1390, 876, 1510, 932), [(1440, 905)], [])],
    blue=[((1498, 916, 1584, 1016), [(1550, 970)], [])],
    pinkish=[((1762, 892, 1930, 1028), [(1880, 960)], [])],
    fur=[((1700, 924, 1868, 1028), [(1790, 950)], [])],
    curtain=[((738, 550, 802, 1002), [(770, 700)], []), ((1498, 558, 1624, 892), [(1540, 700), (1600, 600)], [(1594, 700)])],
    palm=[((1555, 642, 1915, 930), [(1740, 760), (1740, 880)], [])],
    picture=[((2245, 868, 2352, 1285), [(2290, 1130)], [])],
    rail=[((0, 916, 352, 1378), [(150, 929), (336, 1100)], [])],
    stairs=[((0, 1118, 372, 1568), [(200, 1240), (100, 1340), (200, 1470), (330, 1440)], [(60, 1450), (200, 1050)])],
    shelf=[((108, 282, 742, 1308), [(200, 700), (520, 420), (380, 1150), (600, 1060)], [(60, 700), (900, 500)])],
)
SEG = dict(wall=[0], ceiling=[5], floor=[3], window=[8, 14, 1, 2], plant=[17, 66, 125, 4, 9, 135])


def main():
    work = Path(sys.argv[1])
    rgb = cv2.cvtColor(cv2.resize(cv2.imread(str(Path(__file__).parent / "03_true.jpg")), (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    z = np.load(work / "seg.npz")
    seg = {g: np.isin(z["top"], ids) for g, ids in SEG.items()}
    masks = {}
    free()
    sam = SamPredictor(sam_model_registry["vit_tiny"](checkpoint=hf_hub_download("lkeab/hq-sam", "sam_hq_vit_tiny.pth")).cuda().eval())
    with torch.inference_mode(), torch.autocast("cuda", torch.float16):
        sam.set_image(rgb)

        def ask(box, pos, neg):
            m, s, _ = sam.predict(point_coords=np.array(list(pos) + list(neg), np.float32), point_labels=np.array([1] * len(pos) + [0] * len(neg)),
                                  box=np.array(box, np.float32), multimask_output=False, hq_token_only=False)
            return m[0].astype(bool), float(s[0])

        for g, m in seg.items():
            out = np.zeros((H, W), bool)
            n, lbl, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
            for i in range(1, n):
                x, y, w, h, area = st[i]
                if area < 3000:
                    continue
                part = lbl == i
                other = np.zeros((H, W), bool); other[y:y + h, x:x + w] = ~m[y:y + h, x:x + w]
                r, s = ask((x, y, x + w, y + h), points(part, 6), points(other, 4))
                iou = (r & part).sum() / max((r | part).sum(), 1)
                print(f"{g:8s} {x, y, x + w, y + h} score {s:.2f} IoU {iou:.2f}", "" if iou > 0.6 else "SegFormer kept")
                out |= r if iou > 0.6 else part
            masks[g] = out
        for g, jobs in ASK.items():
            masks[g] = np.zeros((H, W), bool)
            for box, pos, neg in jobs:
                r, s = ask(box, pos, neg)
                print(f"{g:8s} {box} score {s:.2f} fills {r[box[1]:box[3], box[0]:box[2]].mean():.2f} of box")
                masks[g] |= r
    del sam; free()

    things = np.zeros((H, W), bool)
    for g in ASK:
        if g not in ("shelf", "stairs"):
            things |= masks[g]
    things |= masks["plant"]
    masks["floor"] &= ~things & ~masks["stairs"] & ~masks["shelf"]
    masks["white"] = (masks["wall"] | masks["ceiling"] | masks["shelf"] | masks["stairs"]) & ~things & ~masks["floor"]

    vit = VitMatteForImageMatting.from_pretrained("hustvl/vitmatte-small-composition-1k", dtype=torch.float16).cuda().eval()
    mw, mh, k = 1536, 1024, np.ones((3, 3), np.uint8)
    small = cv2.resize(rgb, (mw, mh), interpolation=cv2.INTER_AREA).astype(np.float32) / 127.5 - 1
    for g in ("white", "floor", "shade", "sofa"):
        m = cv2.resize(masks[g].astype(np.uint8), (mw, mh), interpolation=cv2.INTER_AREA)
        tri = np.full((mh, mw), 0.5, np.float32)
        tri[cv2.erode(m, k, iterations=4, borderValue=1) > 0] = 1
        tri[cv2.dilate(m, k, iterations=4) == 0] = 0
        with torch.inference_mode():
            a = vit(pixel_values=torch.from_numpy(np.dstack([small, tri]).transpose(2, 0, 1))[None].cuda().half()).alphas[0, 0].float().cpu().numpy()[:mh, :mw]
        assert np.isfinite(a).all()
        masks[g + "_alpha"] = (cv2.resize(np.where(tri == 0.5, a, tri), (W, H)).clip(0, 1) * 255).astype(np.uint8)
    np.savez(work / "masks.npz", **masks)


if __name__ == "__main__":
    main()
