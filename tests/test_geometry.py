import numpy as np
import pytest

from kiroshi.metrics.geometry import to_eval_geometry


def _square(size: int, top: int, left: int, side: int) -> np.ndarray:
    array = np.zeros((1, size, size), dtype=np.float32)
    array[0, top : top + side, left : left + side] = 1.0
    return array


def _center_of_mass(array: np.ndarray) -> np.ndarray:
    weights = array[0].astype(np.float64)
    grid = np.indices(weights.shape) + 0.5
    return (grid * weights).sum(axis=(1, 2)) / weights.sum()


def test_full_and_cropped_maps_are_aligned() -> None:
    full = np.random.default_rng(0).random((2, 256, 256), dtype=np.float32)
    cropped = full[:, 16:240, 16:240]
    masks = full > 0.9
    from_full, masks_from_full = to_eval_geometry(full, masks, crop=True)
    from_cropped, masks_from_cropped = to_eval_geometry(
        cropped, masks[:, 16:240, 16:240], crop=True
    )
    assert from_full.shape == (2, 224, 224)
    np.testing.assert_array_equal(from_full, from_cropped)
    np.testing.assert_array_equal(masks_from_full, masks_from_cropped)


@pytest.mark.parametrize("size", [64, 256, 700, 1024])
def test_centered_square_stays_centered(size: int) -> None:
    square = _square(size, size // 2 - size // 8, size // 2 - size // 8, 2 * (size // 8))
    maps, masks = to_eval_geometry(square, square, crop=True)
    np.testing.assert_allclose(_center_of_mass(maps), [112, 112], atol=0.05)
    np.testing.assert_allclose(_center_of_mass(masks), [112, 112], atol=0.05)


def test_off_center_map_and_mask_stay_aligned() -> None:
    square = _square(1024, 200, 600, 100)
    maps, masks = to_eval_geometry(square, square, crop=True)
    np.testing.assert_allclose(_center_of_mass(maps), [46.5, 146.5], atol=0.05)
    np.testing.assert_allclose(_center_of_mass(masks), [46.5, 146.5], atol=0.05)


@pytest.mark.parametrize("value", [1, 255])
def test_masks_are_binary(value: int) -> None:
    masks = (np.random.default_rng(0).random((2, 700, 700)) > 0.5).astype(np.uint8) * value
    _, aligned = to_eval_geometry(np.zeros((2, 224, 224)), masks, crop=True)
    assert aligned.dtype == bool
    assert aligned.shape == (2, 224, 224)
    assert 0.45 < aligned.mean() < 0.55


def test_without_crop() -> None:
    corner = _square(1024, 0, 0, 40)
    maps, masks = to_eval_geometry(corner, corner)
    assert maps.shape == masks.shape == (1, 256, 256)
    assert masks.sum() == 100
    assert not to_eval_geometry(corner, corner, crop=True)[1].any()


def test_cropped_maps_need_crop() -> None:
    with pytest.raises(ValueError, match="already cropped"):
        to_eval_geometry(np.zeros((1, 224, 224)), np.zeros((1, 256, 256)))


def test_invalid_shapes() -> None:
    with pytest.raises(ValueError, match=r"\[N, H, W\]"):
        to_eval_geometry(np.zeros((256, 256)), np.zeros((1, 256, 256)))
    with pytest.raises(ValueError, match="2 maps for 1 masks"):
        to_eval_geometry(np.zeros((2, 256, 256)), np.zeros((1, 256, 256)))
