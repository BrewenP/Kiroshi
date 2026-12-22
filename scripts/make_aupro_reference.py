"""Freeze anomalib AUPRO values. Run once with `uv sync --extra core --extra baselines`."""

import logging
from pathlib import Path

import numpy as np
import torch
from anomalib.metrics.aupro import _AUPRO  # pyright: ignore[reportMissingImports]
from scipy.ndimage import gaussian_filter

logger = logging.getLogger(__name__)

OUTPUT = Path("tests/fixtures/aupro_reference.npz")
FPR_LIMIT = 0.3
IMAGES, SIZE = 4, 64
CASES = {
    "small_defects": {"sides": (3, 4), "decimals": None},
    "large_defects": {"sides": (24, 30), "decimals": None},
    "many_regions": {"sides": (2, 5, 9, 14), "decimals": None},
    "tied_scores": {"sides": (6, 12), "decimals": 1},
}


def make_case(
    rng: np.random.Generator, sides: tuple[int, ...], decimals: int | None
) -> tuple[np.ndarray, np.ndarray]:
    masks = np.zeros((IMAGES, SIZE, SIZE), dtype=bool)
    for mask in masks[1:]:
        for side in sides:
            top, left = rng.integers(0, SIZE - side, size=2)
            mask[top : top + side, left : left + side] = True
    noise = rng.normal(size=masks.shape)
    maps = np.stack([gaussian_filter(n, 2) for n in noise]) * 4 + masks * 0.8
    if decimals is not None:
        maps = maps.round(decimals)
    return maps.astype(np.float32), masks


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    rng = np.random.default_rng(0)
    arrays: dict[str, np.ndarray] = {}
    for name, params in CASES.items():
        maps, masks = make_case(rng, **params)
        metric = _AUPRO(fpr_limit=FPR_LIMIT)
        metric.update(torch.from_numpy(maps), torch.from_numpy(masks).int())
        value = float(metric.compute())
        arrays |= {f"{name}/maps": maps, f"{name}/masks": masks, f"{name}/aupro": np.array(value)}
        logger.info("%s: %.6f", name, value)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTPUT, **arrays)  # pyright: ignore[reportArgumentType]


if __name__ == "__main__":
    main()
