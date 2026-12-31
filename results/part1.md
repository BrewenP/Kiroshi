# Part 1: PatchCore on MVTec AD

Results of our PatchCore on the 15 categories with seed 0, then on `metal_nut` and `screw` with three seeds, computed on a Kaggle T4 on 2026-12-31. The settings and the commit of each run are in its `_manifest.json`, stored with the scores and the models in a private Hugging Face repository.

- `patchcore`: the image score is reweighted with 9 neighbours (equation 7 of the paper).
- `raw`: the same model without reweighting. Both share the memory bank and the anomaly maps, so the pixel metrics are identical.
- **Escaped**: defective images accepted. **False rejects**: good images rejected. The decision threshold comes from the good images of `val`, never from the images evaluated.

The tables are written by `uv run python scripts/report_part1.py` from the files in [`part1/`](part1/), which also hold the confidence intervals, the results per defect type and the score of each image.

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

**The threshold is the weak point.** AUROC does not depend on a threshold, a production line does. `wood` has an image AUROC of 0.987 but rejects 63 % of its good parts (95 % interval: 42 % to 84 %). Good and defective images are well ordered, but the threshold falls in the wrong place. See [the next section](#why-the-threshold-fails).

**Some defects escape.** The defect types missed most often:

| Category | Defect | Escaped | Image AUROC |
| --- | --- | --- | --- |
| cable | cable_swap | 9 of 12 | 0.955 |
| capsule | scratch | 10 of 23 | 0.975 |
| screw (development images) | thread_side | 3 of 7 | 0.973 |
| cable | poke_insulation | 3 of 10 | 0.948 |
| capsule | faulty_imprint | 6 of 22 | 0.976 |

`cable_swap` is a logical defect: each wire looks normal, only its place is wrong. PatchCore compares small patches with normal patches without looking at their position, which is a likely explanation. The others are mostly small or thin defects.

**Reweighting has no measurable effect.** The table gives the paired difference in image AUROC between the two variants, on the same images. Every interval contains 0 or touches it, and the largest difference is below 0.002.

<!-- reweighting -->
| Category | Reweighted - raw, image AUROC | 95 % interval |
| --- | --- | --- |
| bottle | 0.0000 | 0.0000 to 0.0000 |
| cable | 0.0000 | -0.0009 to 0.0009 |
| capsule | 0.0004 | 0.0000 to 0.0024 |
| carpet | 0.0000 | 0.0000 to 0.0000 |
| grid | -0.0017 | -0.0075 to 0.0000 |
| hazelnut | 0.0000 | 0.0000 to 0.0000 |
| leather | 0.0000 | 0.0000 to 0.0000 |
| pill | 0.0003 | 0.0000 to 0.0011 |
| tile | 0.0000 | 0.0000 to 0.0000 |
| toothbrush | 0.0000 | 0.0000 to 0.0000 |
| transistor | 0.0000 | 0.0000 to 0.0000 |
| wood | 0.0000 | 0.0000 to 0.0000 |
| zipper | -0.0005 | -0.0026 to 0.0000 |
<!-- /reweighting -->

**Localization is uneven.** Pixel AUROC is high everywhere (0.930 to 0.992) because most pixels are normal and easy. Pixel AP, which only rewards the defective pixels found, separates the categories: 0.77 on `bottle`, 0.33 on `grid`, 0.28 on `screw`.

## Why the threshold fails

A first version of this report blamed the small number of good images in `val`. That is not enough. We simulated what the size of `val` causes on its own, when its images and the good test images follow the same distribution, and compared it with what we observe.

<!-- threshold -->
| Category | False rejects | Expected from the size of `val` | Probability of as many | Shift | p-value of the shift | False rejects, recalibrated | Escaped, recalibrated |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bottle | 0 of 20 (0%) | 5.1% | 1.000 | 0.42 | 0.416 | 10% | 0% |
| cable | 2 of 58 (3%) | 4.9% | 0.581 | 0.41 | 0.229 | 4% | 21% |
| capsule | 0 of 23 (0%) | 4.9% | 1.000 | 0.46 | 0.626 | 9% | 5% |
| carpet | 10 of 28 (36%) | 4.0% | < 0.001 | 0.73 | 0.002 | 7% | 4% |
| grid | 7 of 21 (33%) | 4.3% | 0.002 | 0.63 | 0.134 | 9% | 5% |
| hazelnut | 0 of 40 (0%) | 3.1% | 1.000 | 0.24 | < 0.001 | 5% | 0% |
| leather | 5 of 32 (16%) | 4.6% | 0.064 | 0.84 | < 0.001 | 7% | 0% |
| pill | 3 of 26 (12%) | 4.2% | 0.136 | 0.53 | 0.687 | 8% | 21% |
| tile | 0 of 33 (0%) | 4.7% | 1.000 | 0.48 | 0.848 | 8% | 0% |
| toothbrush | 3 of 12 (25%) | 14.7% | 0.279 | 0.61 | 0.499 | 14% | 32% |
| transistor | 1 of 60 (2%) | 5.1% | 0.790 | 0.65 | 0.044 | 4% | 6% |
| wood | 12 of 19 (63%) | 4.4% | < 0.001 | 0.78 | 0.001 | 11% | 6% |
| zipper | 6 of 32 (19%) | 4.6% | 0.035 | 0.74 | 0.002 | 7% | 17% |
<!-- /threshold -->

- **Shift**: probability that a good test image scores higher than a good image of `val`. 0.50 means no shift. Its p-value comes from a permutation test.
- **Recalibrated**: half of the good test images set the threshold, the other half measure the false rejects (mean of 2,000 random halves).

What it shows:

- A small `val` explains about 5 % of false rejects, not 63 %. Over the 13 categories, 49 good images out of 404 are rejected where about 19 are expected.
- On `wood`, `carpet`, `leather` and `zipper`, the good test images score higher than those of `val`: they do not follow the same distribution. More images from the same source as `val` would not fix it.
- `grid` rejects more good images than its size explains (probability 0.002), but its shift is not established (p = 0.13): only its highest scores move away, not the whole group.
- `hazelnut` shifts the other way, which hides the problem instead of causing false rejects.
- `toothbrush` (25 %) is different: with 6 images in `val`, chance alone is a sufficient explanation.
- `val` is drawn from the training folder of MVTec AD, the good test images come from another folder. What differs between them (lighting, batch, physical sample) is not established here.

What it changes: a threshold must be set on good parts taken under the conditions of use, and checked again when these conditions change. On `wood`, recalibrating on 9 such images brings the false rejects from 63 % to about 11 %. It has a price: about 6 % of its defects then escape, against none.

This recalibration is a diagnosis, not a result: it uses good test images, so its figures must not replace those of the first table. The 13 shifts are tested without correction for multiple tests: a p-value just under 0.05, as on `transistor`, proves little on its own.

## Limits

- The final comparison uses the same kind of threshold on `metal_nut` and `screw`. Their good test images are sealed, so a similar shift cannot be ruled out before the final evaluation.
- One seed for the 13 categories with an open test. The effect of the seed is only measured on `metal_nut` and `screw`.
- The anomalib version was run on `bottle` only, by choice.
- `metal_nut` reaches an image AUROC of 1.000 on the development images: this metric cannot show an improvement there. Pixel metrics and `screw` leave more room.
