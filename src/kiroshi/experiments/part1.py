import time
from collections.abc import Callable
from pathlib import Path

from omegaconf import DictConfig

from kiroshi.config import category_config
from kiroshi.evaluation.score import load_frames, run_scoring
from kiroshi.patchcore.training import train_patchcore


def _train_anomalib(cfg: DictConfig) -> Path:
    from kiroshi.baselines.anomalib_patchcore import train_anomalib  # optional dependency

    return train_anomalib(cfg)


TRAINERS: dict[str, Callable[[DictConfig], Path]] = {
    "patchcore": train_patchcore,
    "patchcore_raw": train_patchcore,
    "anomalib_patchcore": _train_anomalib,
}


def run_part1(cfg: DictConfig, output_dir: Path) -> list[Path]:
    """Train one model per category, then score the requested splits."""
    if cfg.model.name not in TRAINERS:
        raise ValueError(f"part1 needs model={' or model='.join(TRAINERS)}")
    load_frames(cfg)
    train = TRAINERS[cfg.model.name]
    written = []
    for category in cfg.data.categories:
        category_cfg = category_config(cfg, category, *cfg.split)
        start = time.perf_counter()
        category_cfg.model.checkpoint = train(category_cfg).as_posix()
        written += run_scoring(category_cfg, fit_seconds=time.perf_counter() - start)
    return written
