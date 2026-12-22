import numpy as np
from torchmetrics.functional.classification import binary_auroc

from kiroshi.metrics.binary_inputs import to_binary_inputs
from kiroshi.metrics.pixel_counts import PixelCounts


def image_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    return float(binary_auroc(*to_binary_inputs(scores, labels)))


def pixel_auroc(maps: np.ndarray, masks: np.ndarray) -> float:
    return float(binary_auroc(*to_binary_inputs(maps, masks)))


def pixel_auroc_from_counts(counts: PixelCounts, indices: np.ndarray) -> float:
    weights = counts.image_weights(indices)
    fpr = weights @ counts.false_positives / (weights @ counts.normal_pixels)
    tpr = weights @ counts.true_positives / (weights @ counts.defect_pixels)
    return float(np.trapezoid(tpr, fpr))
