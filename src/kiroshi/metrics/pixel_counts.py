from dataclasses import dataclass

import numpy as np
from skimage.measure import label as connected_components


@dataclass(frozen=True)
class PixelCounts:
    """Per-image counts at shared decreasing thresholds: [N, T] arrays and [N] totals."""

    false_positives: np.ndarray
    true_positives: np.ndarray
    region_overlaps: np.ndarray
    normal_pixels: np.ndarray
    defect_pixels: np.ndarray
    regions: np.ndarray

    def image_weights(self, indices: np.ndarray) -> np.ndarray:
        return np.bincount(indices, minlength=len(self.regions)).astype(np.float64)


def count_pixels(
    maps: np.ndarray, masks: np.ndarray, fpr_limit: float = 0.3, num_thresholds: int = 1000
) -> PixelCounts:
    if maps.shape != masks.shape or maps.ndim != 3:
        raise ValueError(f"Expected two [N, H, W] arrays, got {maps.shape} and {masks.shape}")
    if not np.isfinite(maps).all():
        raise ValueError("Maps contain NaN or infinite values")
    masks = masks.astype(bool)
    if masks.all() or not masks.any():
        raise ValueError("Pixel metrics need both normal and defective pixels")

    thresholds = _thresholds(maps[~masks], maps[masks], fpr_limit, num_thresholds)
    shape = (len(maps), len(thresholds))
    false_positives, true_positives, region_overlaps = (np.zeros(shape) for _ in range(3))
    regions = np.zeros(len(maps))
    for i, (image_map, mask) in enumerate(zip(maps, masks, strict=True)):
        false_positives[i] = _count_at_or_above(image_map[~mask], thresholds)
        components = np.asarray(connected_components(mask, connectivity=2))
        regions[i] = components.max()
        for region in range(1, components.max() + 1):
            values = image_map[components == region]
            hits = _count_at_or_above(values, thresholds)
            true_positives[i] += hits
            region_overlaps[i] += hits / len(values)
    defect_pixels = masks.sum(axis=(1, 2)).astype(np.float64)
    normal_pixels = masks[0].size - defect_pixels
    return PixelCounts(
        false_positives, true_positives, region_overlaps, normal_pixels, defect_pixels, regions
    )


def _thresholds(
    normal_values: np.ndarray, defect_values: np.ndarray, fpr_limit: float, num_thresholds: int
) -> np.ndarray:
    # Evenly spaced in FPR (AUROC, AUPRO) and in recall (AP), the axes the curves are summed over.
    fpr_grid = np.concatenate(
        [np.linspace(0, fpr_limit, num_thresholds), np.linspace(fpr_limit, 1, num_thresholds)]
    )
    recall_grid = np.linspace(0, 1, num_thresholds)
    at_value = np.unique(
        np.concatenate(
            [_values_at(normal_values, fpr_grid), _values_at(defect_values, recall_grid)]
        )
    )
    just_above = np.nextafter(at_value, np.array(np.inf, dtype=at_value.dtype))
    return np.unique(np.concatenate([at_value, just_above]))[::-1]


def _values_at(values: np.ndarray, fractions: np.ndarray) -> np.ndarray:
    ranks = np.round(fractions * (len(values) - 1)).astype(int)
    return np.sort(values)[::-1][ranks]


def _count_at_or_above(values: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    return len(values) - np.searchsorted(np.sort(values), thresholds, side="left")
