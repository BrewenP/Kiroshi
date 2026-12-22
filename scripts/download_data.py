import logging
from pathlib import Path

import hydra
from omegaconf import DictConfig

from kiroshi.cli import CONFIG_NAME, CONFIG_PATH, prepare
from kiroshi.data.download import (
    DTD_ARCHIVE,
    MVTEC_ARCHIVE,
    counts_markdown,
    extract_archive,
    fetch_archive,
    verify_mvtec,
    write_tree_checksums,
)

logger = logging.getLogger(__name__)

prepare()


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name=CONFIG_NAME)
def main(cfg: DictConfig) -> None:
    data_dir = Path(cfg.paths.data_dir)
    archives_dir = data_dir / "archives"
    mvtec_root = Path(cfg.paths.mvtec_root)
    dtd_root = Path(cfg.paths.dtd_root)
    categories = tuple(cfg.data.categories)

    if not all((mvtec_root / c).is_dir() for c in categories):
        extract_archive(fetch_archive(MVTEC_ARCHIVE, archives_dir), mvtec_root)
    counts = verify_mvtec(mvtec_root, categories)
    write_tree_checksums(mvtec_root)
    (data_dir / "README.md").write_text(counts_markdown(counts), encoding="utf-8", newline="\n")
    logger.info("MVTec AD verified: %d images", sum(r["count"] for r in counts))

    if not dtd_root.is_dir():
        extract_archive(fetch_archive(DTD_ARCHIVE, archives_dir), dtd_root.parent)
    write_tree_checksums(dtd_root)
    logger.info("DTD ready in %s", dtd_root)


if __name__ == "__main__":
    main()
