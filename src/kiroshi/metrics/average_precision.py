import numpy as np
from torchmetrics.functional.classification import binary_average_precision

from kiroshi.metrics.binary_inputs import to_binary_inputs
from kiroshi.metrics.pixel_counts import PixelCounts


def pixel_ap(maps: np.ndarray, masks: np.ndarray) -> float:
    return float(binary_average_precision(*to_binary_inputs(maps, masks)))


def pixel_ap_from_counts(counts: PixelCounts, indices: np.ndarray) -> float:
    weights = counts.image_weights(indices)
    hits = weights @ counts.true_positives
    flagged = hits + weights @ counts.false_positives
    precision = np.divide(hits, flagged, out=np.ones_like(hits), where=flagged > 0)
    recall = hits / (weights @ counts.defect_pixels)
    return float(np.sum(np.diff(recall, prepend=0) * precision))
