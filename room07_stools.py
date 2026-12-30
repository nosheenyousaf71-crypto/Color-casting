"""Photo 07: HQ-SAM (tiny) mask of the two bar stools, measured on an enlarged crop. Writes room07_work/stools.png (3600 x 2400)."""
from pathlib import Path
import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from segment_anything_hq import SamPredictor, sam_model_registry
from room02_edges import free

HERE = Path(__file__).parent
X0, Y0, X1, Y1, Z = 1040, 625, 1350, 1170, 3.5          # crop in 1800 px coordinates, enlargement
ASK = {
    "front": ((1058, 634, 1246, 1160), [(1160, 690), (1150, 760), (1085, 765), (1131, 850), (1138, 1000), (1146, 1120), (1107, 880), (1100, 1000), (1205, 880), (1222, 1000), (1236, 1070), (1090, 906), (1175, 920), (1100, 966), (1080, 797), (1170, 799)],
              [(1080, 850), (1085, 940), (1120, 930), (1160, 950), (1175, 840), (1050, 850), (1180, 1040), (1080, 1060), (1215, 690)]),
    "back": ((1144, 628, 1340, 1062), [(1270, 690), (1260, 745), (1247, 830), (1255, 950), (1263, 1035), (1305, 850), (1318, 940), (1330, 995), (1216, 800), (1164, 830), (1152, 900), (1190, 865), (1290, 880), (1185, 893), (1230, 910), (1270, 768)],
             [(1235, 830), (1280, 830), (1185, 840), (1175, 940), (1280, 930), (1290, 1010), (1320, 720), (1215, 690)]),
}


def main():
    img = cv2.imread(str(HERE / "07_true.jpg")); k = img.shape[1] / 1800
    crop = cv2.resize(img[round(Y0 * k):round(Y1 * k), round(X0 * k):round(X1 * k)], (round((X1 - X0) * Z), round((Y1 - Y0) * Z)), interpolation=cv2.INTER_AREA)
    bright = (np.power(crop / 255.0, 0.6) * 255).astype(np.uint8)          # black stools on a dark floor: easier to see
    t = lambda q: (np.array(q, np.float32).reshape(-1, 2) - (X0, Y0)) * Z
    free()
    sam = SamPredictor(sam_model_registry["vit_tiny"](checkpoint=hf_hub_download("lkeab/hq-sam", "sam_hq_vit_tiny.pth", local_files_only=True)).cuda().eval())
    m = np.zeros(crop.shape[:2], bool)
    with torch.inference_mode(), torch.autocast("cuda", torch.float16):
        sam.set_image(cv2.cvtColor(bright, cv2.COLOR_BGR2RGB))
        for name, (box, pos, neg) in ASK.items():
            r, s, _ = sam.predict(point_coords=t(pos + neg).astype(np.float32), point_labels=np.array([1] * len(pos) + [0] * len(neg)), box=t(box).reshape(4).astype(np.float32), multimask_output=False, hq_token_only=False)
            print(name, f"score {float(s[0]):.2f}, area {r[0].mean():.3f}")
            m |= r[0].astype(bool)
    del sam; free()
    out = np.zeros((2400, 3600), np.uint8)
    out[Y0 * 2:Y1 * 2, X0 * 2:X1 * 2] = (cv2.resize(m.astype(np.float32), ((X1 - X0) * 2, (Y1 - Y0) * 2), interpolation=cv2.INTER_AREA) * 255).astype(np.uint8)
    (HERE / "room07_work").mkdir(exist_ok=True)
    cv2.imwrite(str(HERE / "room07_work/stools.png"), out)
    return bright, m


if __name__ == "__main__":
    import sys
    bright, m = main()
    if len(sys.argv) > 1:
        v = bright.copy(); v[m] = (v[m] * 0.4 + np.array((0, 0, 255)) * 0.6).astype(np.uint8)
        cv2.imwrite(sys.argv[1], np.hstack([bright, v]))
