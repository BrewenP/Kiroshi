import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from kiroshi.metrics.auroc import pixel_auroc
from kiroshi.metrics.average_precision import pixel_ap, pixel_ap_from_counts
from kiroshi.metrics.pixel_counts import count_pixels


def _case(defect_rate: float, decimals: int = 6) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    masks = rng.random((6, 64, 64)) < defect_rate
    maps = 20 + 5 * (rng.normal(size=masks.shape) + 2 * masks)
    return maps.round(decimals).astype(np.float32), masks


@pytest.mark.parametrize(("defect_rate", "decimals"), [(0.1, 6), (0.005, 6), (0.1, 0)])
def test_matches_sklearn(defect_rate: float, decimals: int) -> None:
    maps, masks = _case(defect_rate, decimals)
    expected = average_precision_score(masks.ravel(), maps.ravel())
    assert pixel_ap(maps, masks) == pytest.approx(expected, abs=1e-6)
    from_counts = pixel_ap_from_counts(count_pixels(maps, masks), np.arange(6))
    assert from_counts == pytest.approx(expected, abs=2e-3)


def test_computed_by_hand() -> None:
    # Defects ranked 1st and 3rd of 4: AP = 0.5 * 1 + 0.5 * 2 / 3.
    maps = np.array([[[4.0, 3.0], [2.0, 1.0]]])
    masks = np.array([[[1, 0], [1, 0]]])
    assert pixel_ap(maps, masks) == pytest.approx(0.5 + 1 / 3)
    assert pixel_ap(masks.astype(float), masks) == 1


def test_constant_map_scores_the_defect_rate() -> None:
    _, masks = _case(0.1)
    assert pixel_ap(np.ones(masks.shape), masks) == pytest.approx(masks.mean())


def test_small_defects_lower_ap_but_not_auroc() -> None:
    large, small = _case(0.1), _case(0.005)
    assert pixel_auroc(*small) == pytest.approx(pixel_auroc(*large), abs=0.03)
    assert pixel_ap(*small) < pixel_ap(*large) - 0.3
