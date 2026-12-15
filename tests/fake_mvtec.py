from pathlib import Path

import numpy as np
from PIL import Image

from kiroshi.data.categories import EXPECTED_COUNTS

FAKE_SIZE = 64

# Arbitrary split of the defective counts of spec section 3.2 across defect types.
FAKE_DEFECT_COUNTS = {
    "metal_nut": {"bent": 25, "color": 22, "flip": 23, "scratch": 23},
    "screw": {
        "manipulated_front": 24,
        "scratch_head": 24,
        "scratch_neck": 24,
        "thread_side": 24,
        "thread_top": 23,
    },
}


def _save_image(path: Path, rng: np.random.Generator) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = rng.integers(0, 256, size=(FAKE_SIZE, FAKE_SIZE, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(path)


def _save_mask(path: Path, rng: np.random.Generator) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mask = np.zeros((FAKE_SIZE, FAKE_SIZE), dtype=np.uint8)
    top, left = rng.integers(8, FAKE_SIZE - 24, size=2)
    mask[top : top + 16, left : left + 16] = 255
    Image.fromarray(mask).save(path)


def make_fake_category(
    root: Path,
    category: str,
    train_good: int,
    test_good: int,
    defects: dict[str, int],
    seed: int = 0,
) -> None:
    rng = np.random.default_rng(seed)
    base = root / category
    for i in range(train_good):
        _save_image(base / "train" / "good" / f"{i:03d}.png", rng)
    for i in range(test_good):
        _save_image(base / "test" / "good" / f"{i:03d}.png", rng)
    for defect_type, count in defects.items():
        for i in range(count):
            _save_image(base / "test" / defect_type / f"{i:03d}.png", rng)
            _save_mask(base / "ground_truth" / defect_type / f"{i:03d}_mask.png", rng)


def make_fake_core_category(root: Path, category: str) -> None:
    expected = EXPECTED_COUNTS[category]
    make_fake_category(
        root,
        category,
        train_good=expected["train_good"],
        test_good=expected["test_total"] - expected["test_defective"],
        defects=FAKE_DEFECT_COUNTS[category],
    )
