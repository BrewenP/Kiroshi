import logging
from collections.abc import Callable
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from kiroshi.cli import CONFIG_NAME, CONFIG_PATH, prepare
from kiroshi.experiments.dummy import run_dummy
from kiroshi.experiments.part1 import run_part1

logger = logging.getLogger(__name__)

prepare()

EXPERIMENTS: dict[str, Callable[[DictConfig, Path], object]] = {
    "dummy": run_dummy,
    "part1": run_part1,
}


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name=CONFIG_NAME)
def main(cfg: DictConfig) -> None:
    name = cfg.experiment.name
    if name not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment '{name}', expected one of {sorted(EXPERIMENTS)}")
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    EXPERIMENTS[name](cfg, output_dir)


if __name__ == "__main__":
    main()
