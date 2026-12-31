**English** | [Français](decisions.fr.md)

# The main decisions

## PatchCore rather than a more recent model

PatchCore needs no training, it is short enough to be reimplemented and it can be checked against anomalib. However, it is *no longer the best performer*: recent models such as Dinomaly do better on harder datasets.

## Following anomalib rather than the original code

When the two differ, we follow anomalib. The results can then be compared **number by number**, which is much stricter than comparing two means. The full comparison was only made on `bottle`.

## Not cropping the images

The PatchCore paper cuts off the edges of the images. We do not, because on `screw` we would lose **2.7 % of the defect pixels**, and up to 54 % for one of the defects. In exchange, there are 31 % more patches to process.

## Comparing on `metal_nut` and `screw`

According to published results, a model trained on generated defects beats **DRAEM, an anomaly detection method,** on `metal_nut`, but loses on `screw`. These are therefore *two opposite cases*, which makes the comparison more interesting. The limit is that PatchCore is already almost perfect on `metal_nut`: the pixel metrics will be the ones to look at.

## Setting the threshold without any defect

The threshold comes only from good parts, since we assume that we have no defects. This is more realistic, but **more fragile**, as we saw on `wood`.

## Drawing images at random, not pixels

For the confidence intervals, whole images are drawn at random. The pixels of one image look alike, so drawing them separately would give intervals that are *far too optimistic*. Since there are few images, the intervals are wide.
