from pathlib import Path

from omegaconf import DictConfig

from kiroshi.config import category_config
from kiroshi.evaluation.score import load_frames, run_scoring
from kiroshi.patchcore.training import train_patchcore

PATCHCORE_MODELS = ("patchcore", "patchcore_raw")


def run_part1(cfg: DictConfig, output_dir: Path) -> list[Path]:
    """Fill a memory bank per category, then score the requested splits."""
    if cfg.model.name not in PATCHCORE_MODELS:
        raise ValueError(f"part1 needs model={' or model='.join(PATCHCORE_MODELS)}")
    load_frames(cfg)
    written = []
    for category in cfg.data.categories:
        category_cfg = category_config(cfg, category, *cfg.split)
        category_cfg.model.checkpoint = train_patchcore(category_cfg).as_posix()
        written += run_scoring(category_cfg)
    return written
