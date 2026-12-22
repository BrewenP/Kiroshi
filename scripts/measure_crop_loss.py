import logging
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig
from PIL import Image

from kiroshi.cli import CONFIG_NAME, CONFIG_PATH, prepare
from kiroshi.data.categories import CORE_CATEGORIES
from kiroshi.data.mvtec import load_split
from kiroshi.metrics.geometry import to_eval_geometry

logger = logging.getLogger(__name__)

prepare()


def defect_pixels(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        mask = np.asarray(image.convert("L"))[None] > 127
    _, full = to_eval_geometry(mask, mask)
    _, cropped = to_eval_geometry(mask, mask, crop=True)
    return int(full.sum()), int(cropped.sum())


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name=CONFIG_NAME)
def main(cfg: DictConfig) -> None:
    root = Path(cfg.paths.mvtec_root)
    for category in CORE_CATEGORIES:
        df = load_split(category, ["pool"], Path(cfg.paths.splits_dir))
        counts = np.array([defect_pixels(root / path) for path in df["mask_path"]])
        for defect_type in ["all", *sorted(df["defect_type"].unique())]:
            rows = counts if defect_type == "all" else counts[df["defect_type"] == defect_type]
            full, cropped = rows.sum(axis=0)
            logger.info("%s/%s: %.2f %% lost", category, defect_type, 100 * (1 - cropped / full))


if __name__ == "__main__":
    main()
