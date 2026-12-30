"""Photo 08: HQ-SAM (tiny) masks of the things that keep their colour. Writes room08_work/things.png (3600 x 2400).

Each thing: crop in 1800 px coordinates, box, points on it, points beside it.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from segment_anything_hq import SamPredictor, sam_model_registry

from room02_edges import free

HERE = Path(__file__).parent
ASK = {
    "red chair": ((870, 760, 1220, 1110), (893, 788, 1189, 1083), [(940, 950), (1030, 950), (1060, 860), (1150, 830), (1130, 910), (970, 1035), (1040, 1066), (1120, 945), (1060, 1000), (960, 870)], [(1095, 1010), (880, 1040), (1010, 780), (1195, 850), (1200, 960), (1080, 960)]),
    "sofa": ((470, 640, 870, 910), (488, 665, 845, 888), [(550, 720), (590, 770), (690, 735), (630, 735), (660, 770), (790, 790), (825, 820), (770, 850), (510, 770), (780, 870)], [(760, 700), (640, 680), (870, 800), (480, 660), (860, 880)]),
    "pillow": ((470, 640, 870, 910), (582, 697, 682, 767), [(630, 735), (600, 710)], [(560, 720), (640, 680), (650, 780)]),
    "orange seat": ((470, 640, 870, 910), (556, 808, 692, 842), [(600, 825), (640, 825)], [(560, 800), (700, 780)]),
    "lamp shade": ((420, 660, 570, 830), (478, 682, 538, 724), [(505, 710), (515, 698), (500, 696)], [(470, 720), (550, 700), (500, 735)]),
    "lamp foot": ((420, 660, 570, 830), (438, 795, 494, 815), [(465, 806), (480, 805)], [(510, 805), (440, 820), (470, 822)]),
    "leather chair": ((480, 740, 780, 1200), (505, 760, 744, 1200), [(620, 920), (715, 820), (650, 1000), (580, 1100), (640, 1120), (525, 1000), (690, 960), (522, 920)], [(730, 1000), (760, 860), (450, 1000), (697, 1130), (560, 800), (690, 1050)]),
    "candle": ((40, 630, 230, 1020), (58, 648, 212, 1008), [(139, 720), (138, 810), (137, 840), (136, 890), (140, 970), (100, 992), (185, 965)], [(100, 700), (180, 750), (60, 920), (200, 900), (105, 900)]),
    "painting": ((760, 210, 980, 510), (788, 241, 945, 477), [(820, 280), (900, 380), (850, 450), (930, 260), (800, 440)], [(775, 350), (960, 350), (860, 225), (860, 495)]),
    "stove glass": ((930, 590, 1100, 870), (954, 665, 1016, 810), [(980, 740), (963, 700), (1005, 790), (985, 680)], [(985, 630), (1050, 740), (985, 830), (1050, 630)]),
}


def main():
    img = cv2.imread(str(HERE / "08_true.jpg")); k = img.shape[1] / 1800
    free()
    sam = SamPredictor(sam_model_registry["vit_tiny"](checkpoint=hf_hub_download("lkeab/hq-sam", "sam_hq_vit_tiny.pth", local_files_only=True)).cuda().eval())
    out = np.zeros((2400, 3600), np.uint8)
    last = None
    with torch.inference_mode(), torch.autocast("cuda", torch.float16):
        for name, (crop, box, pos, neg) in ASK.items():
            x0, y0, x1, y1 = crop
            z = 1024 / max(x1 - x0, y1 - y0)
            if crop != last:
                q = cv2.resize(img[round(y0 * k):round(y1 * k), round(x0 * k):round(x1 * k)], (round((x1 - x0) * z), round((y1 - y0) * z)), interpolation=cv2.INTER_AREA)
                sam.set_image(cv2.cvtColor((np.power(q / 255.0, 0.7) * 255).astype(np.uint8), cv2.COLOR_BGR2RGB)); last = crop
            t = lambda p: ((np.array(p, np.float32).reshape(-1, 2) - (x0, y0)) * z).astype(np.float32)
            m, s, _ = sam.predict(point_coords=t(pos + neg), point_labels=np.array([1] * len(pos) + [0] * len(neg)), box=t(box).reshape(4), multimask_output=False, hq_token_only=False)
            m = cv2.resize(m[0].astype(np.float32), ((x1 - x0) * 2, (y1 - y0) * 2), interpolation=cv2.INTER_AREA)
            print(f"{name:14s} score {float(s[0]):.2f}  area {m.mean():.3f}")
            part = out[y0 * 2:y1 * 2, x0 * 2:x1 * 2]
            np.maximum(part, (m * 255).astype(np.uint8), out=part)
    del sam; free()
    (HERE / "room08_work").mkdir(exist_ok=True)
    cv2.imwrite(str(HERE / "room08_work/things.png"), out)
    if len(sys.argv) > 1:
        v = cv2.resize(img, (3600, 2400), interpolation=cv2.INTER_AREA).astype(np.float32)
        a = out[..., None] / 255 * 0.55
        cv2.imwrite(sys.argv[1], (v * (1 - a) + a * np.array((255, 0, 255))).astype(np.uint8)[1260:2400, 0:2440])


if __name__ == "__main__":
    main()
