"""Show where kitchen_fix.py changes "kitchen.jpeg".

    python kitchen_mask.py    # writes kitchen_mask_v8.jpg (overlay and mask, no correction)

The final straightening moves the whole photo a little and is not part of the mask.
"""
import cv2
import numpy as np
from PIL import Image

from kitchen_fix import (H, HERE, PANES, SKY_REFLECTION, SKYLIGHT, W, burner_grates, corrections, door_glare, ellipse, label,
                         lamp_glow, poly, stove_steel, tile_glare)


def main():
    src = np.asarray(Image.open(HERE / "kitchen.jpeg").convert("RGB"))
    small = cv2.resize(src, (W, H), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    L = lab[..., 0]
    colour = np.maximum.reduce([m for m, _, _ in corrections(lab).values()] +
                               [stove_steel(L), burner_grates(L), ellipse(SKYLIGHT, 5), ellipse(SKY_REFLECTION, 8)])
    light = np.clip(np.maximum(door_glare(L), lamp_glow(L)) / 6 + np.abs(tile_glare(L)) / 3, 0, 1)
    light = np.maximum(light, np.maximum(poly(PANES[0], 1), poly(PANES[1], 1)))
    colour, light = (np.clip(m, 0, 1).astype(np.float32) for m in (colour, light))

    vis = cv2.cvtColor(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB).astype(np.float32) * 0.8
    for m, c in ((colour, (0, 110, 255)), (light, (255, 110, 0))):
        vis = vis * (1 - 0.6 * m[..., None]) + 0.6 * m[..., None] * np.array(c, np.float32)
    bar = lambda im, text: np.vstack([label(np.zeros((50, W, 3), np.uint8), text), im])
    gray = cv2.cvtColor((np.maximum(colour, light) * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    out = np.hstack([bar(vis.clip(0, 255).astype(np.uint8), "Blue: colour cast   Orange: glare, glow, window view"),
                     bar(gray, "Mask (white = selected)")])
    Image.fromarray(out).save(HERE / "kitchen_mask_v8.jpg", quality=92)
    print(f"colour {colour.mean() * 100:.1f}% of photo, light {light.mean() * 100:.1f}%")


if __name__ == "__main__":
    main()
