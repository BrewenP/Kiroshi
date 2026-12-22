import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from kiroshi.metrics.auroc import image_auroc, pixel_auroc, pixel_auroc_from_counts
from kiroshi.metrics.pixel_counts import count_pixels

LABELS = np.array([0, 0, 0, 1, 1])


@pytest.mark.parametrize(("offset", "scale"), [(0, 1), (30, 5), (-1000, 0.01)])
def test_matches_sklearn_at_any_scale(offset: float, scale: float) -> None:
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, size=500)
    scores = (rng.normal(size=500) + labels) * scale + offset
    assert image_auroc(scores, labels) == pytest.approx(roc_auc_score(labels, scores), abs=1e-6)


def test_matches_sklearn_with_ties() -> None:
    rng = np.random.default_rng(1)
    labels, scores = rng.integers(0, 2, size=300), rng.integers(0, 5, size=300)
    assert image_auroc(scores, labels) == pytest.approx(roc_auc_score(labels, scores), abs=1e-6)


@pytest.mark.parametrize(
    ("scores", "expected"),
    [([1, 2, 3, 40, 50], 1.0), ([50, 40, 30, 2, 1], 0.0), ([7, 7, 7, 7, 7], 0.5)],
)
def test_extreme_cases(scores: list[int], expected: float) -> None:
    assert image_auroc(np.array(scores), LABELS) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("scores", "labels", "message"),
    [
        ([1.0, 2.0], [0, 0], "both good and defective"),
        ([1.0, 2.0], [1, 1], "both good and defective"),
        ([], [], "empty"),
        ([1.0, np.nan], [0, 1], "NaN"),
        ([1.0], [0, 1], "for labels"),
    ],
)
def test_invalid_inputs(scores: list[float], labels: list[int], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        image_auroc(np.array(scores), np.array(labels))


def test_pixel_auroc() -> None:
    rng = np.random.default_rng(2)
    masks = rng.random((4, 32, 32)) > 0.9
    maps = (rng.normal(size=masks.shape) + masks).astype(np.float32)
    expected = roc_auc_score(masks.ravel(), maps.ravel())
    assert pixel_auroc(maps, masks) == pytest.approx(expected, abs=1e-6)
    from_counts = pixel_auroc_from_counts(count_pixels(maps, masks), np.arange(4))
    assert from_counts == pytest.approx(expected, abs=1e-3)
