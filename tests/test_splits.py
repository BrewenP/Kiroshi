from pathlib import Path

import pytest

from fake_mvtec import FAKE_DEFECT_COUNTS, make_fake_category
from kiroshi.data.categories import EXPECTED_COUNTS
from kiroshi.data.splits import (
    SPLIT_COLUMNS,
    make_splits,
    read_splits,
    stable_hash,
    write_splits,
)


@pytest.mark.parametrize("category", ["metal_nut", "screw"])
def test_counts_match_the_dataset(fake_mvtec: Path, category: str) -> None:
    df = make_splits(fake_mvtec, category)
    expected = EXPECTED_COUNTS[category]
    good = df[df["defect_type"] == "good"]
    defective = df[df["label"] == 1]
    assert list(df.columns) == SPLIT_COLUMNS
    assert good["split"].isin(["train", "val"]).sum() == expected["train_good"]
    assert (good["split"] == "val").sum() == round(0.1 * expected["train_good"])
    assert len(defective) == expected["test_defective"]
    assert (df["split"].isin(["pool", "test"])).sum() == expected["test_total"]
    assert set(defective["defect_type"]) == set(expected["defect_types"])


@pytest.mark.parametrize("category", ["metal_nut", "screw"])
def test_pool_is_a_third_of_each_defect_type(fake_mvtec: Path, category: str) -> None:
    df = make_splits(fake_mvtec, category)
    for defect_type, n in FAKE_DEFECT_COUNTS[category].items():
        rows = df[df["defect_type"] == defect_type]
        assert (rows["split"] == "pool").sum() == n // 3
        assert (rows["split"] == "test").sum() == n - n // 3


@pytest.mark.parametrize("category", ["metal_nut", "screw"])
def test_pool_and_test_are_disjoint(fake_mvtec: Path, category: str) -> None:
    df = make_splits(fake_mvtec, category)
    pool = set(df.loc[df["split"] == "pool", "image_path"])
    test = set(df.loc[df["split"] == "test", "image_path"])
    assert pool and test
    assert pool.isdisjoint(test)
    assert df["image_path"].is_unique


def test_splits_are_deterministic(fake_mvtec: Path, tmp_path: Path) -> None:
    first, second = tmp_path / "a.csv", tmp_path / "b.csv"
    write_splits(make_splits(fake_mvtec, "screw"), first)
    write_splits(make_splits(fake_mvtec, "screw"), second)
    assert first.read_bytes() == second.read_bytes()


def test_flip_is_not_generatable(fake_mvtec: Path) -> None:
    df = make_splits(fake_mvtec, "metal_nut")
    assert not df.loc[df["defect_type"] == "flip", "generatable"].any()
    others = df[(df["label"] == 1) & (df["defect_type"] != "flip")]
    assert others["generatable"].all()
    assert not df.loc[df["label"] == 0, "generatable"].any()


def test_masks_only_for_defects(fake_mvtec: Path) -> None:
    df = make_splits(fake_mvtec, "metal_nut")
    assert (df.loc[df["label"] == 0, "mask_path"] == "").all()
    assert df.loc[df["label"] == 1, "mask_path"].str.endswith("_mask.png").all()


def test_read_splits_roundtrip(fake_mvtec: Path, tmp_path: Path) -> None:
    df = make_splits(fake_mvtec, "metal_nut")
    path = tmp_path / "metal_nut.csv"
    write_splits(df, path)
    loaded = read_splits(path)
    assert loaded.equals(df)


def test_missing_mask_raises(tmp_path: Path) -> None:
    make_fake_category(tmp_path, "toy", train_good=2, test_good=1, defects={"crack": 2})
    (tmp_path / "toy" / "ground_truth" / "crack" / "000_mask.png").unlink()
    with pytest.raises(FileNotFoundError):
        make_splits(tmp_path, "toy")


def test_stable_hash_is_crc32() -> None:
    assert stable_hash("scratch") == 2420464247
