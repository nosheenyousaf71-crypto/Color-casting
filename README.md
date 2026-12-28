# Color casting

Two Python scripts that reduce a yellow color cast in photos of rooms while keeping warm light warm.

![Original, strength 0.3 and strength 0.5 for two rooms](lab_ab_compare.jpg)

*Left to right: original, strength 0.3, strength 0.5. Only the walls and ceiling are corrected.*

## Scripts

### `lab_wall_balance.py`

This script made the image above.

1. SegFormer-B2 (trained on ADE20K) finds the walls and ceiling.
2. Sunlit areas, wood and wrongly labelled objects are taken out of the mask.
3. Inside the mask, the yellow part of the LAB `b` channel is reduced by the chosen strength. The red part of `a` is reduced by the same share. Lightness is not changed.

With `--mode b`, only `b` is reduced. On walls that also have some red in them, this can leave a pink tint, so `ab` is the default.

### `gray_world.py`

Gray World white balance for the whole image, with adjustable strength. Warm pixels stop at neutral instead of turning blue, and blown highlights do not turn green.

## Usage

```
pip install -r requirements.txt

python lab_wall_balance.py --strength 0.3 0.5
python gray_world.py "room 1.jpg" "room 2.jpg" --strength 0.3 0.5 0.7
```

`lab_wall_balance.py` reads `room 1.jpg` and `room 2.jpg` from the current folder. Use `--src` and `--out` to choose other folders. The SegFormer model is downloaded from Hugging Face on the first run.

Both scripts write results as new files, such as `room1_lab_ab_s03.jpg`, and overwrite earlier results with the same name. The original photos are not changed.

## Limits

- The mask settings in `ROOMS` are tuned by hand for these two photos. A new photo needs its own entry there.
- In room 1, part of the wooden window sill is still caught by the mask and looks slightly faded.
- The original photos are not included in this repository.
