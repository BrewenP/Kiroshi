from pathlib import Path

import numpy as np
import pytest

from kiroshi.metrics.aupro import aupro, aupro_from_counts
from kiroshi.metrics.auroc import pixel_auroc
from kiroshi.metrics.pixel_counts import count_pixels

REFERENCE = Path(__file__).parent / "fixtures" / "aupro_reference.npz"
CASES = ("small_defects", "large_defects", "many_regions", "tied_scores")


def _toy_case() -> tuple[np.ndarray, np.ndarray]:
    # 2 images of 4x4, 20 normal pixels, one region of 8 pixels and one of 4.
    maps = np.array(
        [
            [[0.9, 0.9, 0.9, 0.9], [0.5, 0.5, 0.5, 0.5], [0.7, 0.7, 0.4, 0.4], [0.4] * 4],
            [[0.8, 0.8, 0.4, 0.4], [0.4, 0.4, 0.1, 0.1], [0.1] * 4, [0.1] * 4],
        ]
    )
    masks = np.zeros((2, 4, 4), dtype=bool)
    masks[0, :2] = True
    masks[1, 0] = True
    return maps, masks


def test_toy_case_computed_by_hand() -> None:
    # (FPR, PRO) points: (0, 0.5), (0.1, 0.5), (0.1, 0.75), (0.5, 1).
    # The limit 0.3 falls between two points: PRO(0.3) = 0.875.
    # Area = 0.1 * 0.5 + 0.2 * (0.75 + 0.875) / 2 = 0.2125, divided by 0.3.
    assert aupro(*_toy_case()) == pytest.approx(0.2125 / 0.3, abs=1e-6)


def test_limit_on_a_curve_point() -> None:
    assert aupro(*_toy_case(), fpr_limit=0.1) == pytest.approx(0.5, abs=1e-6)


def test_perfect_map() -> None:
    _, masks = _toy_case()
    assert aupro(masks.astype(np.float32), masks) == pytest.approx(1.0)


def test_small_and_large_regions_weigh_the_same() -> None:
    masks = np.zeros((1, 32, 32), dtype=bool)
    masks[0, :16, :16] = True
    masks[0, 30, 30] = True
    only_large, only_small = np.zeros((1, 32, 32)), np.zeros((1, 32, 32))
    only_large[0, :16, :16] = 1
    only_small[0, 30, 30] = 1
    assert aupro(only_large, masks) == pytest.approx(aupro(only_small, masks))
    assert pixel_auroc(only_large, masks) > pixel_auroc(only_small, masks) + 0.4


def test_diagonal_pixels_form_one_region() -> None:
    masks = np.eye(8, dtype=bool)[None]
    assert count_pixels(masks.astype(float), masks).regions.tolist() == [1]


@pytest.mark.parametrize("case", CASES)
def test_matches_anomalib(case: str) -> None:
    with np.load(REFERENCE) as reference:
        maps, masks, expected = (reference[f"{case}/{key}"] for key in ("maps", "masks", "aupro"))
    assert aupro(maps, masks) == pytest.approx(float(expected), abs=1e-3)


def test_counts_can_be_resampled() -> None:
    with np.load(REFERENCE) as reference:
        maps, masks = reference["many_regions/maps"], reference["many_regions/masks"]
    draw = np.array([0, 2, 2, 3])
    from_counts = aupro_from_counts(count_pixels(maps, masks), draw)
    assert from_counts == pytest.approx(aupro(maps[draw], masks[draw]), abs=1e-3)


def test_invalid_inputs() -> None:
    maps, masks = _toy_case()
    with pytest.raises(ValueError, match="both normal and defective"):
        aupro(maps, np.zeros_like(masks))
    with pytest.raises(ValueError, match=r"\[N, H, W\]"):
        aupro(maps[0], masks[0])
    with pytest.raises(ValueError, match="NaN"):
        aupro(np.full_like(maps, np.nan), masks)
