import logging

import hydra
from omegaconf import DictConfig

from kiroshi.cli import CONFIG_NAME, CONFIG_PATH, prepare
from kiroshi.evaluation.score import run_scoring

logger = logging.getLogger(__name__)

prepare()


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name=CONFIG_NAME)
def main(cfg: DictConfig) -> None:
    logger.info("%d split(s) scored", len(run_scoring(cfg)))


if __name__ == "__main__":
    main()
