from pathlib import Path

import pytest
import torch
from torch import Tensor
from torch.utils.data import DataLoader

from kiroshi.patchcore.model import PatchCore


def _good_images(n: int, seed: int) -> Tensor:
    generator = torch.Generator().manual_seed(seed)
    return 0.05 * torch.randn(n, 3, 64, 64, generator=generator)


def _model(**settings) -> PatchCore:
    # The backbone is random here: the seed gives every model the same one.
    torch.manual_seed(0)
    model = PatchCore("resnet18", pretrained=False, **settings)
    images = [{"image": image} for image in _good_images(6, seed=1)]
    model.fit(DataLoader(images, batch_size=4))  # type: ignore[arg-type]
    return model


def _image_with_defect() -> Tensor:
    image = _good_images(1, seed=2)
    image[:, :, 40:56, 8:24] = 3 * torch.randn(
        3, 16, 16, generator=torch.Generator().manual_seed(3)
    )
    return image


def test_fit_keeps_ten_percent_of_the_patches() -> None:
    assert _model().bank.shape == (6 * 8 * 8 // 10, 384)


def test_defect_scores_higher_and_is_located() -> None:
    images = torch.cat([_good_images(1, seed=2), _image_with_defect()])
    scores, maps = _model().predict(images)
    assert scores.shape == (2,)
    assert maps.shape == (2, 64, 64)
    assert scores[1] > scores[0]
    row, column = divmod(int(maps[1].argmax()), 64)
    assert 32 <= row < 64
    assert 0 <= column < 32


def test_without_reweighting_the_score_is_the_largest_distance() -> None:
    images = _image_with_defect()
    raw, raw_maps = _model(reweight=False).predict(images)
    weighted, weighted_maps = _model(reweight=True).predict(images)
    assert 0 < weighted < raw
    torch.testing.assert_close(raw_maps, weighted_maps)

    model = _model(reweight=False)
    patches = model.extractor(images).permute(0, 2, 3, 1).reshape(64, -1)
    expected = torch.cdist(patches, model.bank).amin(dim=1).max()
    torch.testing.assert_close(raw[0], expected)


def test_large_distances_do_not_overflow() -> None:
    scores, _ = _model().predict(1000 * _image_with_defect())
    assert torch.isfinite(scores).all()


def test_save_and_load(tmp_path: Path) -> None:
    images = _image_with_defect()
    model = _model(n_neighbors=5)
    model.save(tmp_path / "model.pt")
    torch.manual_seed(0)
    loaded = PatchCore.load(tmp_path / "model.pt")
    assert loaded.settings == model.settings
    for expected, actual in zip(model.predict(images), loaded.predict(images), strict=True):
        torch.testing.assert_close(actual, expected)


def test_predict_before_fit() -> None:
    model = PatchCore("resnet18", pretrained=False)
    with pytest.raises(RuntimeError, match="empty"):
        model.predict(torch.zeros(1, 3, 64, 64))
