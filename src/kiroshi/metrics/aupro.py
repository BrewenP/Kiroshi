import numpy as np

from kiroshi.metrics.pixel_counts import PixelCounts, count_pixels


def aupro(
    maps: np.ndarray, masks: np.ndarray, fpr_limit: float = 0.3, num_thresholds: int = 1000
) -> float:
    counts = count_pixels(maps, masks, fpr_limit, num_thresholds)
    return aupro_from_counts(counts, np.arange(len(maps)), fpr_limit)


def aupro_from_counts(counts: PixelCounts, indices: np.ndarray, fpr_limit: float = 0.3) -> float:
    weights = counts.image_weights(indices)
    fpr = weights @ counts.false_positives / (weights @ counts.normal_pixels)
    pro = weights @ counts.region_overlaps / (weights @ counts.regions)
    return _area_up_to(fpr, pro, fpr_limit) / fpr_limit


def _area_up_to(x: np.ndarray, y: np.ndarray, limit: float) -> float:
    end = int(np.searchsorted(x, limit, side="right"))
    if x[end - 1] < limit:
        slope = (y[end] - y[end - 1]) / (x[end] - x[end - 1])
        y_limit = y[end - 1] + slope * (limit - x[end - 1])
        x, y = np.append(x[:end], limit), np.append(y[:end], y_limit)
    else:
        x, y = x[:end], y[:end]
    return float(np.trapezoid(y, x))
