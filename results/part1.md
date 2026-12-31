# Part 1: PatchCore on MVTec AD

Results of our PatchCore on the 15 categories with seed 0, then on `metal_nut` and `screw` with three seeds, computed on a Kaggle T4 on 2026-12-31. The settings and the commit of each run are in its `_manifest.json`, stored with the scores and the models in a private Hugging Face repository.

- `patchcore`: the image score is reweighted with 9 neighbours (equation 7 of the paper).
- `raw`: the same model without reweighting. Both share the memory bank and the anomaly maps, so the pixel metrics are identical.
- **Escaped**: defective images accepted. **False rejects**: good images rejected. The decision threshold comes from the good images of `val`, never from the images evaluated.

The tables are written by `uv run python scripts/report_part1.py` from the files in [`part1/`](part1/), which also hold the confidence intervals and the results per defect type.

## 13 categories, official test images

Evaluated on `pool` and `test` together, which is the official test of MVTec AD.

<!-- test -->
| Category | Good / defective | Image AUROC | Image AUROC, raw | Pixel AUROC | Pixel AP | AUPRO | Escaped | Escaped, raw | False rejects | False rejects, raw |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bottle | 20 / 63 | 1.000 | 1.000 | 0.985 | 0.768 | 0.944 | 0.0% | 0.0% | 0.0% | 0.0% |
| cable | 58 / 92 | 0.986 | 0.986 | 0.984 | 0.661 | 0.928 | 13.0% | 12.0% | 3.4% | 3.4% |
| capsule | 23 / 109 | 0.990 | 0.989 | 0.990 | 0.457 | 0.924 | 21.1% | 21.1% | 0.0% | 0.0% |
| carpet | 28 / 89 | 0.987 | 0.987 | 0.991 | 0.636 | 0.946 | 1.1% | 1.1% | 35.7% | 28.6% |
| grid | 21 / 57 | 0.987 | 0.989 | 0.981 | 0.328 | 0.907 | 1.8% | 1.8% | 33.3% | 33.3% |
| hazelnut | 40 / 70 | 1.000 | 1.000 | 0.988 | 0.570 | 0.948 | 0.0% | 0.0% | 0.0% | 0.0% |
| leather | 32 / 92 | 1.000 | 1.000 | 0.992 | 0.444 | 0.975 | 0.0% | 0.0% | 15.6% | 18.8% |
| pill | 26 / 141 | 0.948 | 0.948 | 0.980 | 0.755 | 0.948 | 9.9% | 9.2% | 11.5% | 11.5% |
| tile | 33 / 84 | 1.000 | 1.000 | 0.955 | 0.508 | 0.867 | 1.2% | 1.2% | 0.0% | 0.0% |
| toothbrush | 12 / 30 | 0.919 | 0.919 | 0.989 | 0.552 | 0.881 | 0.0% | 0.0% | 25.0% | 25.0% |
| transistor | 60 / 40 | 0.994 | 0.994 | 0.972 | 0.647 | 0.945 | 7.5% | 7.5% | 1.7% | 1.7% |
| wood | 19 / 60 | 0.987 | 0.987 | 0.930 | 0.452 | 0.883 | 0.0% | 0.0% | 63.2% | 63.2% |
| zipper | 32 / 119 | 0.978 | 0.978 | 0.981 | 0.469 | 0.933 | 0.8% | 0.8% | 18.8% | 18.8% |
| **mean** |  | 0.983 | 0.983 | 0.978 | 0.557 | 0.925 | 4.3% | 4.2% | 16.0% | 15.7% |
<!-- /test -->

## `metal_nut` and `screw`, development images

The test images of these two categories stay sealed until the final evaluation. They are evaluated here on the good images of `val` and the defects of `pool`.

<!-- val_pool -->
| Category | Good / defective | Image AUROC | Image AUROC, raw | Pixel AUROC | Pixel AP | AUPRO | Escaped | Escaped, raw | False rejects | False rejects, raw |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| metal_nut | 22 / 29 | 1.000 | 1.000 | 0.992 | 0.905 | 0.956 | 0.0% | 0.0% | 4.5% | 4.5% |
| screw | 32 / 38 | 0.991 | 0.991 | 0.992 | 0.282 | 0.956 | 13.2% | 13.2% | 3.1% | 3.1% |
<!-- /val_pool -->

These figures must not be averaged with the first table, nor compared with published results: there are few defects (29 and 38), and the false reject rate is optimistic because the threshold comes from the same good images.

## Effect of the seed

`patchcore` on `metal_nut` and `screw`, same development images, seeds 0, 1 and 2. The images and the split stay the same: the seed only changes the random draw of the coreset, the 10 % of vectors kept in the memory bank.

<!-- seeds -->
| Category | Seed | Image AUROC | Pixel AUROC | Pixel AP | AUPRO | Escaped | False rejects |
| --- | --- | --- | --- | --- | --- | --- | --- |
| metal_nut | 0 | 1.000 | 0.992 | 0.905 | 0.956 | 0.0% | 4.5% |
| metal_nut | 1 | 1.000 | 0.992 | 0.904 | 0.955 | 0.0% | 4.5% |
| metal_nut | 2 | 1.000 | 0.992 | 0.905 | 0.956 | 0.0% | 4.5% |
| metal_nut | mean | 1.000 | 0.992 | 0.905 | 0.956 | 0.0% | 4.5% |
| metal_nut | max - min | 0.000 | 0.000 | 0.001 | 0.001 | 0.0% | 0.0% |
| screw | 0 | 0.991 | 0.992 | 0.282 | 0.956 | 13.2% | 3.1% |
| screw | 1 | 0.984 | 0.991 | 0.277 | 0.954 | 13.2% | 3.1% |
| screw | 2 | 0.974 | 0.991 | 0.285 | 0.949 | 15.8% | 3.1% |
| screw | mean | 0.983 | 0.991 | 0.282 | 0.953 | 14.0% | 3.1% |
| screw | max - min | 0.017 | 0.001 | 0.008 | 0.008 | 2.6% | 0.0% |
<!-- /seeds -->

- `metal_nut` is stable: the image AUROC is 1.000 with every seed, and the pixel metrics move by about 0.001.
- `screw` moves more: the image AUROC goes from 0.974 to 0.991. Most of it comes from two defect types, `thread_side` (0.920 to 0.973) and `manipulated_front` (0.961 to 0.988). With 7 and 8 images, a few pairs of images in another order are enough.
- The false reject rate does not move because the threshold and the rate come from the same good images: it cannot show anything here.
- Consequence for the final comparison: on `screw`, a gap of less than about 0.02 in image AUROC between two methods can come from the seed alone. Three seeds per method are needed, and seed 0 is the best of the three here: the 0.991 of the table above is on the high side.

These six models are the PatchCore reference of the final comparison:

| Category | Seed | MLflow run |
| --- | --- | --- |
| metal_nut | 0 | `ae08ad91018a40bf9a52f17c488dff9b` |
| metal_nut | 1 | `e71e6ceeea0f4b76b16f03a5c4ebb2e4` |
| metal_nut | 2 | `0d0bb8aa84224e979bdba7df61e762e5` |
| screw | 0 | `78f75b2922b6455590f5cbd3daf09735` |
| screw | 1 | `728a2d3ff5464d3dbb227f43f8f6e938` |
| screw | 2 | `69e334aa420640828893999f57a0341f` |

All were made from commit `a135dfd`, with `test_unsealed=false`. In the Hugging Face repository, the model of a run is `models/patchcore_<category>_s<seed>/model.pt` and its scores are in `scores/patchcore_<category>_s<seed>/`.

## Reading

**Ranking is good.** The mean image AUROC is 0.983 on the 13 categories. The results published by anomalib average 0.980 on the same 13 categories ([source](https://github.com/open-edge-platform/anomalib/blob/main/src/anomalib/models/image/patchcore/README.md)). Three categories differ by more than 0.01:

| Category | Ours | anomalib, published | Gap |
| --- | --- | --- | --- |
| grid | 0.987 | 0.959 | +0.028 |
| pill | 0.948 | 0.924 | +0.024 |
| toothbrush | 0.919 | 0.933 | -0.014 |

This comparison is indicative: our bank is filled with 90 % of the training images, since 10 % are kept for the threshold, and the versions differ. The only direct check, on the same images, was made on `bottle`: both reach 1.000. For `toothbrush`, the gap is far smaller than the uncertainty: with 12 good images, the 95 % interval goes from 0.806 to 1.000.

**The threshold is the weak point.** AUROC does not depend on a threshold, a production line does. `wood` has an image AUROC of 0.987 but rejects 63 % of its good parts (95 % interval: 42 % to 84 %). `carpet` (36 %), `grid` (33 %) and `toothbrush` (25 %) follow. Good and defective images are well ordered, but the good images of the test score higher than the good images of `val` that set the threshold. There are only 24 to 28 of them for most of these categories, and 6 for `toothbrush`: a threshold taken from so few images is fragile.

**Some defects escape.** The defect types missed most often:

| Category | Defect | Escaped | Image AUROC |
| --- | --- | --- | --- |
| cable | cable_swap | 9 of 12 | 0.955 |
| capsule | scratch | 10 of 23 | 0.975 |
| screw (development images) | thread_side | 3 of 7 | 0.973 |
| cable | poke_insulation | 3 of 10 | 0.948 |
| capsule | faulty_imprint | 6 of 22 | 0.976 |

`cable_swap` is a logical defect: each wire looks normal, only its place is wrong. PatchCore compares small patches with normal patches without looking at their position, which is a likely explanation. The others are mostly small or thin defects.

**Reweighting changes nothing visible.** The mean image AUROC is 0.983 with and without it. The largest difference is 0.009 on one defect type (`grid`, `glue`). The rates move by one or two images per category.

**Localization is uneven.** Pixel AUROC is high everywhere (0.930 to 0.992) because most pixels are normal and easy. Pixel AP, which only rewards the defective pixels found, separates the categories: 0.77 on `bottle`, 0.33 on `grid`, 0.28 on `screw`.

## Limits

- One seed for the 13 categories with an open test. The effect of the seed is only measured on `metal_nut` and `screw`.
- The anomalib version was run on `bottle` only, by choice.
- `metal_nut` reaches an image AUROC of 1.000 on the development images: this metric cannot show an improvement there. Pixel metrics and `screw` leave more room.
