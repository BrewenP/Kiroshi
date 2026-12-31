import os
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from kiroshi.data.categories import CORE_CATEGORIES
from kiroshi.data.splits import read_splits
from kiroshi.data.transforms import empty_mask, image_to_tensor, mask_to_tensor

UNSEAL_ENV_VAR = "KIROSHI_UNSEAL_TEST"
SPLITS_DIR_ENV_VAR = "KIROSHI_SPLITS_DIR"
SEALED_SPLIT = "test"
VALID_SPLITS = ("train", "val", "pool", "test")


class SealedTestError(RuntimeError):
    pass


def default_splits_dir() -> Path:
    return Path(os.environ.get(SPLITS_DIR_ENV_VAR, "splits"))


def is_test_unsealed() -> bool:
    return os.environ.get(UNSEAL_ENV_VAR) == "1"


def load_split(
    category: str,
    splits: Sequence[str],
    splits_dir: Path | None = None,
) -> pd.DataFrame:
    unknown = set(splits) - set(VALID_SPLITS)
    if unknown:
        raise ValueError(f"Unknown splits: {sorted(unknown)}")
    if SEALED_SPLIT in splits and category in CORE_CATEGORIES and not is_test_unsealed():
        raise SealedTestError(
            f"The '{SEALED_SPLIT}' split of '{category}' is sealed until the final evaluation. "
            f"Set {UNSEAL_ENV_VAR}=1 only for the final evaluation."
        )
    df = read_splits((splits_dir or default_splits_dir()) / f"{category}.csv")
    selected = df.loc[df["split"].isin(list(splits))]
    return pd.DataFrame(selected).reset_index(drop=True)


def take_fraction(frame: pd.DataFrame, fraction: float) -> pd.DataFrame:
    count = max(1, round(fraction * len(frame)))
    rows = np.linspace(0, len(frame) - 1, count).round().astype(int)
    return frame.iloc[rows].reset_index(drop=True)


class MVTecDataset(Dataset):
    def __init__(
        self,
        split_df: pd.DataFrame,
        root: Path,
        image_size: int,
        crop_size: int | None,
        transform: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]
        | None = None,
        return_mask: bool = True,
    ) -> None:
        self.records = split_df.to_dict("records")
        self.root = Path(root)
        self.image_size = image_size
        self.crop_size = crop_size
        self.transform = transform
        self.return_mask = return_mask

    def __len__(self) -> int:
        return len(self.records)

    def _load_mask(self, mask_path: str) -> torch.Tensor:
        if not mask_path:
            return empty_mask(self.image_size, self.crop_size)
        with Image.open(self.root / mask_path) as mask:
            return mask_to_tensor(mask, self.image_size, self.crop_size)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        with Image.open(self.root / record["image_path"]) as image:
            tensor = image_to_tensor(image, self.image_size, self.crop_size)
        mask = self._load_mask(record["mask_path"])
        if self.transform is not None:
            tensor, mask = self.transform(tensor, mask)
        item = {
            "image": tensor,
            "label": int(record["label"]),
            "defect_type": record["defect_type"],
            "path": record["image_path"],
        }
        if self.return_mask:
            item["mask"] = mask
        return item
