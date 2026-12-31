import logging
from pathlib import Path

import hydra
from huggingface_hub import HfApi
from omegaconf import DictConfig

from kiroshi.cli import CONFIG_NAME, CONFIG_PATH, prepare
from kiroshi.hub import upload_outputs

logger = logging.getLogger(__name__)

prepare()


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name=CONFIG_NAME)
def main(cfg: DictConfig) -> None:
    # HfApi reads HF_TOKEN from the environment.
    logger.info("Uploaded: %s", upload_outputs(Path(cfg.paths.output_dir), HfApi()))


if __name__ == "__main__":
    main()
