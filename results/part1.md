# Part 1: PatchCore on MVTec AD

Results of our PatchCore on the 15 categories, seed 0, computed on a Kaggle T4 on 2026-12-31. The settings and the commit of each run are in its `_manifest.json`, stored with the scores and the models in a private Hugging Face repository.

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

- One seed. The variation due to the coreset draw is not measured here.
- The anomalib version was run on `bottle` only, by choice.
- `metal_nut` reaches an image AUROC of 1.000 on the development images: this metric cannot show an improvement there. Pixel metrics and `screw` leave more room.
