"""Photo 04: HQ-SAM (tiny) masks for the things from hand-placed boxes; glass, ceiling and floor edge are straight lines, so polygons.

    python room04_edges.py <work folder>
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
    chair=[((998, 1072, 1606, 1568), [(1100, 1150), (1300, 1180), (1400, 1400), (1050, 1400), (1590, 1400), (1280, 1240)], [(1290, 1270), (1400, 1530), (900, 1200)])],
    sofa=[((1770, 1012, 2352, 1568), [(1830, 1200), (1800, 1420), (2000, 1350), (2200, 1200), (2250, 1060), (1950, 1220)], [(1700, 1350), (2100, 950)])],
    teal=[((1825, 1015, 2090, 1208), [(1950, 1100)], [])],
    shade=[((1748, 772, 1926, 896), [(1800, 830), (1890, 830)], [])],
    curtain=[((1618, 355, 1800, 1195), [(1650, 700), (1720, 700), (1780, 500), (1700, 1100)], [(1850, 600), (1500, 400)])],
    palm=[((2180, 625, 2352, 980), [(2290, 665), (2300, 880), (2300, 790)], [(2250, 1000), (2230, 720)])],
)
GLASS = [[[0, 121], [939, 332], [948, 334], [948, 1184], [0, 1360]], [[1001, 366], [1610, 494], [1611, 1045], [1300, 1108], [1001, 1165]]]
CEILING = [[590, 0], [2352, 0], [2352, 204], [1795, 390], [1650, 356]]
FLOOR = [[130, 1568], [1000, 1335], [1480, 1196], [1622, 1158], [1800, 1140], [1800, 1200], [2010, 1568]]

SOFA_END = [[2000, 1480], [2352, 1490], [2352, 1568], [2010, 1568]]
FEET = [[[1466, 1437], [1480, 1428], [1575, 1490], [1572, 1505], [1560, 1508]], [[1004, 1497], [1022, 1500], [1076, 1568], [1045, 1568], [1010, 1527]]]


def main():
    work = Path(sys.argv[1])
    rgb = cv2.cvtColor(cv2.resize(cv2.imread(str(Path(__file__).parent / "04_true.jpg")), (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    masks = {}
    free()
    sam = SamPredictor(sam_model_registry["vit_tiny"](checkpoint=hf_hub_download("lkeab/hq-sam", "sam_hq_vit_tiny.pth")).cuda().eval())
    with torch.inference_mode(), torch.autocast("cuda", torch.float16):
        sam.set_image(rgb)
        for g, jobs in ASK.items():
            masks[g] = np.zeros((H, W), bool)
            for box, pos, neg in jobs:
                m, s, _ = sam.predict(point_coords=np.array(pos + neg, np.float32), point_labels=np.array([1] * len(pos) + [0] * len(neg)),
                                      box=np.array(box, np.float32), multimask_output=False, hq_token_only=False)
                print(f"{g:8s} score {float(s[0]):.2f} fills {m[0][box[1]:box[3], box[0]:box[2]].mean():.2f} of box")
                keep = np.zeros((H, W), bool); keep[box[1]:box[3], box[0]:box[2]] = True
                masks[g] |= m[0].astype(bool) & keep
    del sam; free()

    def area(*polys):
        m = np.zeros((H, W), np.uint8)
        for q in polys:
            cv2.fillPoly(m, [np.array(q, np.int32)], 1)
        return m > 0
    lab = cv2.cvtColor(cv2.GaussianBlur(rgb, (0, 0), 1).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    masks["palm"] &= lab[..., 1] < -4                       # only the leaves, not the wall between them
    masks["teal"] &= lab[..., 1] < -3
    feet = area(*FEET)
    masks["chair"] &= ~feet
    masks["sofa"] = (masks["sofa"] | area(SOFA_END)) & ~masks["teal"]
    things = np.any(list(masks.values()), axis=0)
    masks["window"] = area(*GLASS) & ~things
    masks["floor"] = area(FLOOR) & ~things & ~feet
    masks["ceiling"] = area(CEILING) & ~things
    masks["wall"] = ~(things | masks["window"] | masks["floor"] | masks["ceiling"])
    np.savez(work / "masks.npz", **masks)
    over = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) * 0.5
    for (g, m), v in zip(masks.items(), np.random.default_rng(3).integers(0, 255, (len(masks), 3))):
        over[m] += 0.5 * v
    cv2.imwrite(str(work / "masks.jpg"), over.astype(np.uint8))


if __name__ == "__main__":
    main()
