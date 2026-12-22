import logging

import hydra
from omegaconf import DictConfig

from kiroshi.cli import CONFIG_NAME, CONFIG_PATH, prepare
from kiroshi.evaluation.evaluate import run_evaluation

logger = logging.getLogger(__name__)

prepare()


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name=CONFIG_NAME)
def main(cfg: DictConfig) -> None:
    logger.info("Metrics written to %s", run_evaluation(cfg))


if __name__ == "__main__":
    main()
