# Color casting

Python scripts that remove color casts from two interior photos, a kitchen and a living room. Each cast is corrected inside its own soft mask, so the rest of the photo is not white balanced as a whole.

## Kitchen

![Kitchen, final result](kitchen_fixed_v8.jpg)

![Kitchen mask](kitchen_mask_v8.jpg)

*Mask. Blue: color cast. Orange: glare, lamp glow and the view through the window.*

## Living room

![Living room, final result](living_fixed_v7.jpg)

![Living room mask](living_mask_v3.jpg)

*Mask of the first step. Blue: cove light spill. Orange: floor glare. Later steps also correct the walls, window, shelf, cabinets and kitchen passage; their masks are built in the code.*

## How it works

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

## Limits

- The polygons are drawn by hand for these two photos. Another photo needs its own.
- The original photos are not included in this repository.

## Photo credit

Living room photo: Maksym Vakhtbovych, as named in the photo's metadata. The version shown here is edited.
