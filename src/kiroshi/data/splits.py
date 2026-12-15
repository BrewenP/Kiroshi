import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from kiroshi.data.categories import NON_GENERATABLE_DEFECTS

SPLIT_COLUMNS = [
    "image_path",
    "mask_path",
    "category",
    "label",
    "defect_type",
    "split",
    "generatable",
]
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
SPLIT_SEED = 42
VAL_FRACTION = 0.1
POOL_FRACTION_DENOMINATOR = 3


def stable_hash(text: str) -> int:
    return zlib.crc32(text.encode("utf-8"))


def list_images(directory: Path) -> list[Path]:
    return sorted(p for p in directory.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def _mask_path(root: Path, category: str, defect_type: str, image: Path) -> str:
    mask = root / category / "ground_truth" / defect_type / f"{image.stem}_mask.png"
    if not mask.is_file():
        raise FileNotFoundError(f"Missing ground truth mask: {mask}")
    return mask.relative_to(root).as_posix()


def _row(
    root: Path,
    image: Path,
    category: str,
    defect_type: str,
    split: str,
) -> dict:
    is_good = defect_type == "good"
    return {
        "image_path": image.relative_to(root).as_posix(),
        "mask_path": "" if is_good else _mask_path(root, category, defect_type, image),
        "category": category,
        "label": 0 if is_good else 1,
        "defect_type": defect_type,
        "split": split,
        "generatable": not is_good and defect_type not in NON_GENERATABLE_DEFECTS.get(category, ()),
    }


def make_splits(root: Path, category: str, seed: int = SPLIT_SEED) -> pd.DataFrame:
    category_dir = root / category
    rows: list[dict] = []

    train_good = list_images(category_dir / "train" / "good")
    n_val = round(VAL_FRACTION * len(train_good))
    val_idx = set(np.random.default_rng(seed).permutation(len(train_good))[:n_val].tolist())
    for i, image in enumerate(train_good):
        rows.append(_row(root, image, category, "good", "val" if i in val_idx else "train"))

    test_dir = category_dir / "test"
    for image in list_images(test_dir / "good"):
        rows.append(_row(root, image, category, "good", "test"))

    defect_types = sorted(d.name for d in test_dir.iterdir() if d.is_dir() and d.name != "good")
    for defect_type in defect_types:
        images = list_images(test_dir / defect_type)
        order = np.random.default_rng(seed + stable_hash(defect_type)).permutation(len(images))
        n_pool = len(images) // POOL_FRACTION_DENOMINATOR
        pool_idx = set(order[:n_pool].tolist())
        for i, image in enumerate(images):
            split = "pool" if i in pool_idx else "test"
            rows.append(_row(root, image, category, defect_type, split))

    return pd.DataFrame(rows, columns=SPLIT_COLUMNS)


def write_splits(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")


def read_splits(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"mask_path": str}, keep_default_na=False)
    df["generatable"] = df["generatable"].astype(str).str.lower() == "true"
    return df
