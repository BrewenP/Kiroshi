from pathlib import Path

import pytest
import torch

from kiroshi.data.mvtec import (
    UNSEAL_ENV_VAR,
    MVTecDataset,
    SealedTestError,
    default_splits_dir,
    load_split,
)


@pytest.fixture(autouse=True)
def sealed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(UNSEAL_ENV_VAR, raising=False)


@pytest.mark.parametrize("category", ["metal_nut", "screw"])
def test_core_test_split_is_sealed(fake_splits_dir: Path, category: str) -> None:
    with pytest.raises(SealedTestError):
        load_split(category, ["pool", "test"], splits_dir=fake_splits_dir)


@pytest.mark.parametrize("value", ["0", "true", ""])
def test_only_exact_unseal_value_opens(
    fake_splits_dir: Path, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv(UNSEAL_ENV_VAR, value)
    with pytest.raises(SealedTestError):
        load_split("screw", ["test"], splits_dir=fake_splits_dir)


def test_unseal_opens_test(fake_splits_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(UNSEAL_ENV_VAR, "1")
    df = load_split("screw", ["test"], splits_dir=fake_splits_dir)
    assert len(df) > 0
    assert (df["split"] == "test").all()


def test_non_core_test_is_not_sealed(fake_splits_dir: Path) -> None:
    df = load_split("bottle", ["test"], splits_dir=fake_splits_dir)
    assert (df["split"] == "test").all()


def test_load_split_filters(fake_splits_dir: Path) -> None:
    df = load_split("metal_nut", ["train", "val", "pool"], splits_dir=fake_splits_dir)
    assert set(df["split"]) == {"train", "val", "pool"}


def test_unknown_split_raises(fake_splits_dir: Path) -> None:
    with pytest.raises(ValueError, match="Unknown splits"):
        load_split("screw", ["holdout"], splits_dir=fake_splits_dir)


def test_default_splits_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("KIROSHI_SPLITS_DIR", raising=False)
    assert default_splits_dir() == Path("splits")
    monkeypatch.setenv("KIROSHI_SPLITS_DIR", str(tmp_path))
    assert default_splits_dir() == tmp_path


@pytest.mark.parametrize(("image_size", "crop_size", "side"), [(256, 224, 224), (64, None, 64)])
def test_dataset_items(
    fake_mvtec: Path, fake_splits_dir: Path, image_size: int, crop_size: int | None, side: int
) -> None:
    df = load_split("metal_nut", ["val", "pool"], splits_dir=fake_splits_dir)
    dataset = MVTecDataset(df, fake_mvtec, image_size=image_size, crop_size=crop_size)
    assert len(dataset) == len(df)
    labels = set()
    for i in (0, len(dataset) - 1):
        item = dataset[i]
        assert item["image"].shape == (3, side, side)
        assert item["mask"].shape == (1, side, side)
        assert set(item["mask"].unique().tolist()) <= {0.0, 1.0}
        labels.add(item["label"])
        if item["label"] == 0:
            assert item["mask"].sum() == 0
        else:
            assert item["mask"].sum() > 0
    assert labels == {0, 1}


def test_dataset_transform_and_no_mask(fake_mvtec: Path, fake_splits_dir: Path) -> None:
    df = load_split("screw", ["pool"], splits_dir=fake_splits_dir)

    def flip(image: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return image.flip(-1), mask.flip(-1)

    plain = MVTecDataset(df, fake_mvtec, 64, None)
    flipped = MVTecDataset(df, fake_mvtec, 64, None, transform=flip, return_mask=False)
    item = flipped[0]
    assert "mask" not in item
    assert torch.equal(item["image"], plain[0]["image"].flip(-1))
    assert item["path"] == df.loc[0, "image_path"]
