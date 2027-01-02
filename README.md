# Color casting

Python scripts that remove color casts from interior and exterior photos. Each cast is corrected inside its own soft mask, so the rest of the photo is not white balanced as a whole.

## How it works

This describes the first two photos, a kitchen and a living room. The numbered photos follow below.

1. Hand-drawn polygons, combined with color and brightness limits, select each area. The mask edges are soft.
2. Inside a mask, the LAB `a` and `b` channels move to neutral, or to the color of clean wood on the floor.
3. Lightness (`L`) changes only where glare, lamp glow, a lens flare or sunlight on the window blind is reduced, and in the kitchen's window view.
4. The smooth part of the light is separated from the grain, so wood texture stays. One small burnt-out spot by the living room passage has no grain left in the photo; it is borrowed from the boards beside it.
5. The kitchen photo is also straightened slightly.

No generative AI model is used to make the images.

## Usage

```
pip install -r requirements.txt
```

Kitchen, with the original saved as `kitchen.jpeg`:

```
python kitchen_fix.py
python kitchen_mask.py
```

Living room, with the original saved as `living room.jpg`. Each step reads the result of the one before it:

```
python living_mask.py
python living_final.py
python living_glow.py
python living_final5.py
python living_final6.py
python living_final7.py
```

`living_fix.py` and `living_spill.py` are earlier versions. The later scripts import functions from them, so they are needed but do not have to be run.

## Numbered photos (02 to 08)

These scripts read `NN_true.jpg` from the project folder. Masks come from SegFormer, Depth Anything V2, HQ-SAM and ViTMatte, plus outlines measured by hand. The correction changes LAB `a` and `b`; lightness changes only in a few chosen places.

- `room02_seg_depth.py`, `roomNN_edges.py`, `room07_stools.py`, `room08_*.py`: build the masks.
- `color casting v2/living_mask.py NN` and `color casting v2/living_final.py NN`: mask and correction for photos 02, 03, 05, 06 and 07.
- `cast_delta.py`: correction for photo 04. `roomNN_work/floor.json` holds its hand-measured areas.
- `room08_final.py`: correction for photo 08.

The mask steps also need `torch`, `transformers`, `huggingface_hub` and `segment_anything_hq`, which are not in `requirements.txt`.

## Kitchen 2

Both scripts read the original, saved as `kitchen 2.jpg` in the project folder, and use the same hand-measured mask.

```
python kitchen2_final.py
python kitchen2_v2.py
```

### Version 1

`kitchen2_final.py`: the yellow cast is taken off the white surfaces only (ceiling, cabinets, doors, trim, stairs). They go to fully neutral and lightness stays as it was. Full size: [kitchen2_final.jpg](kitchen2_final.jpg)

![Version 1, before and after](kitchen2_compare.jpg)

### What changed from version 1 to version 2

The mask was good and stayed the same. The colors were reworked, starting again from the original photo:

| Area | Version 1 | Version 2 |
|---|---|---|
| Ceiling | flat dark grey | brighter, very slightly warm white |
| Cabinets, doors, trim, railing | looked blue | clean soft white |
| Walls | looked more orange next to the neutral whites | soft natural beige |
| Worktop and dishwasher | looked pink-brown | neutral grey, reflections kept |
| Wood floor and table | unchanged | natural wood color, slightly less saturated than the original |

### Version 2

`kitchen2_v2.py`: the result after these changes. It also prints the average LAB values before and after. Full size: [kitchen2_final_v2.jpg](kitchen2_final_v2.jpg)

![Version 2, before and after](kitchen2_before_after_v2.jpg)

## Limits

- The polygons are drawn by hand for these photos. Another photo needs its own.
- The original photos, mask data and other results are not included in this repository. Only the results and side-by-sides of Kitchen 2 are.
