import logging
from pathlib import Path

import hydra
from omegaconf import DictConfig

from kiroshi.cli import CONFIG_NAME, CONFIG_PATH, prepare
from kiroshi.data.splits import make_splits, write_splits

logger = logging.getLogger(__name__)

prepare()


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name=CONFIG_NAME)
def main(cfg: DictConfig) -> None:
    root = Path(cfg.paths.mvtec_root)
    splits_dir = Path(cfg.paths.splits_dir)
    for category in cfg.data.categories:
        df = make_splits(root, category)
        write_splits(df, splits_dir / f"{category}.csv")
        logger.info("%s: %s", category, df["split"].value_counts().to_dict())


if __name__ == "__main__":
    main()
