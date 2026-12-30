"""Photo 08: one HQ-SAM (tiny) mask per thing -> room08_work/sam.npz (3600 x 2400, uint8). Prompts in 1800 px coordinates."""
from pathlib import Path

import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from segment_anything_hq import SamPredictor, sam_model_registry

from room02_edges import free
from room08_things import ASK

HERE = Path(__file__).parent
MORE = {
    "hanging plant": ((590, 280, 790, 510), (610, 298, 770, 498), [(690, 425), (650, 370), (735, 385), (640, 450), (742, 455), (690, 330), (715, 440), (625, 355), (690, 480)], [(600, 480), (775, 330), (600, 420), (720, 325)]),
    "upper plant": ((460, 0, 740, 220), (478, 0, 666, 166), [(500, 15), (530, 25), (600, 20), (585, 60), (640, 35), (620, 70), (600, 125), (545, 45)], [(700, 100), (560, 60), (640, 130), (500, 90)]),
    "trailing plant": ((520, 190, 700, 330), (536, 205, 685, 315), [(640, 232), (612, 280), (575, 290), (660, 255), (625, 275)], [(560, 240), (690, 300), (600, 220), (600, 320)]),
    "stove": ((930, 580, 1100, 880), (951, 600, 1081, 862), [(985, 630), (1050, 630), (1050, 740), (985, 740), (985, 830), (1045, 815)], [(940, 700), (1095, 700), (1000, 590)]),
    "pipe": ((960, 150, 1140, 620), (1030, 165, 1072, 604), [(1050, 186), (1055, 300), (1055, 450), (1055, 590)], [(1030, 300), (1080, 300), (1080, 500)]),
    "curtain": ((1060, 0, 1330, 910), (1134, 0, 1204, 898), [(1145, 200), (1165, 400), (1185, 200), (1185, 600), (1160, 700), (1190, 850)], [(1115, 300), (1230, 300), (1230, 700), (1100, 700)]),
    "table": ((0, 780, 760, 1200), (0, 836, 706, 1200), [(300, 860), (250, 1050), (450, 1000), (60, 950), (430, 1120), (400, 900), (60, 1140)], [(620, 950), (130, 930), (300, 800), (200, 1180), (480, 1180)]),
    "small chair": ((100, 1090, 320, 1200), (146, 1145, 258, 1200), [(215, 1180), (240, 1175)], [(150, 1130), (290, 1150)]),
    "side table": ((400, 660, 580, 850), (422, 784, 555, 840), [(520, 810), (450, 825), (530, 800)], [(465, 805), (560, 760), (430, 780), (505, 705)]),
    "beam": ((290, 0, 760, 370), (312, 0, 737, 352), [(400, 40), (500, 130), (600, 230), (690, 310), (450, 60)], [(400, 150), (600, 80), (600, 330), (750, 200)]),
}


def main():
    img = cv2.imread(str(HERE / "08_true.jpg")); k = img.shape[1] / 1800
    free()
    sam = SamPredictor(sam_model_registry["vit_tiny"](checkpoint=hf_hub_download("lkeab/hq-sam", "sam_hq_vit_tiny.pth", local_files_only=True)).cuda().eval())
    out, last = {}, None
    with torch.inference_mode(), torch.autocast("cuda", torch.float16):
        for name, (crop, box, pos, neg) in {**ASK, **MORE}.items():
            x0, y0, x1, y1 = crop
            z = 1024 / max(x1 - x0, y1 - y0)
            if crop != last:
                q = cv2.resize(img[round(y0 * k):round(y1 * k), round(x0 * k):round(x1 * k)], (round((x1 - x0) * z), round((y1 - y0) * z)), interpolation=cv2.INTER_AREA)
                sam.set_image(cv2.cvtColor((np.power(q / 255.0, 0.7) * 255).astype(np.uint8), cv2.COLOR_BGR2RGB)); last = crop
            t = lambda p: ((np.array(p, np.float32).reshape(-1, 2) - (x0, y0)) * z).astype(np.float32)
            m, s, _ = sam.predict(point_coords=t(pos + neg), point_labels=np.array([1] * len(pos) + [0] * len(neg)), box=t(box).reshape(4), multimask_output=False, hq_token_only=False)
            full = np.zeros((2400, 3600), np.uint8)
            full[y0 * 2:y1 * 2, x0 * 2:x1 * 2] = cv2.resize(m[0].astype(np.float32), ((x1 - x0) * 2, (y1 - y0) * 2), interpolation=cv2.INTER_AREA) * 255
            print(f"{name:15s} score {float(s[0]):.2f}")
            out[name] = full
    del sam; free()
    np.savez_compressed(HERE / "room08_work/sam.npz", **out)


if __name__ == "__main__":
    main()
