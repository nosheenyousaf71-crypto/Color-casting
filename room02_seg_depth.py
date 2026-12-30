"""Steps 1 and 4: SegFormer class probabilities and Depth Anything V2 depth, one model at a time, fp16.

    python room02_seg_depth.py <work folder> [photo, default 02_true.jpg]
"""
import gc, sys, time
from pathlib import Path
import cv2
import numpy as np
import torch
from transformers import AutoModelForDepthEstimation, SegformerForSemanticSegmentation

W, H = 2352, 1568
GROUPS = dict(wall=[0], ceiling=[5], floor=[3], window=[8, 1, 14], sofa=[23, 39, 30, 57, 131], lamp=[36, 82], plant=[17, 66, 125, 4, 9, 135],
              stairs=[53, 59, 121, 42, 93])


def main():
    work = Path(sys.argv[1])
    img = cv2.imread(str(Path(__file__).parent / (sys.argv[2] if len(sys.argv) > 2 else "02_true.jpg")))
    rgb = cv2.cvtColor(cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    mean, std = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)

    def tensor(w, h):
        x = (cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255 - mean) / std
        return torch.from_numpy(x.transpose(2, 0, 1))[None].cuda().half()

    def run(cls, name, size):
        t = time.time()
        torch.cuda.reset_peak_memory_stats()
        m = cls.from_pretrained(name, dtype=torch.float16, local_files_only=True).cuda().eval()
        with torch.inference_mode():
            r = m(pixel_values=tensor(*size))
        out = (r.logits if hasattr(r, "logits") else r.predicted_depth[None]).float().cpu()
        del m, r
        gc.collect(); torch.cuda.empty_cache()
        print(name, tuple(out.shape), "finite", bool(out.isfinite().all()), f"{time.time() - t:.1f}s peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MB")
        return out

    p = run(SegformerForSemanticSegmentation, "nvidia/segformer-b2-finetuned-ade-512-512", (1152, 768)).softmax(1)
    top = p.argmax(1)[0]
    n = torch.bincount(top.flatten(), minlength=150)
    print("classes:", {int(i): round(100 * float(n[i]) / top.numel(), 1) for i in n.argsort(descending=True)[:22]})
    up = lambda q: torch.nn.functional.interpolate(q, (H, W), mode="bilinear", align_corners=False)
    np.savez(work / "seg.npz", top=cv2.resize(top.numpy().astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST),
             **{g: (up(p[:, ids].sum(1, keepdim=True))[0, 0].numpy() * 255).astype(np.uint8) for g, ids in GROUPS.items()})
    d = up(run(AutoModelForDepthEstimation, "depth-anything/Depth-Anything-V2-Small-hf", (1036, 700)))[0, 0].numpy()
    np.save(work / "disp.npy", d.astype(np.float32))


if __name__ == "__main__":
    main()
