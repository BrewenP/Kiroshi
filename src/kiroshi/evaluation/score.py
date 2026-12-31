import logging
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from kiroshi.config import category_config, data_fraction
from kiroshi.data.mvtec import MVTecDataset, load_split, take_fraction
from kiroshi.evaluation.protocol import AnomalyModel
from kiroshi.evaluation.random_model import RandomModel
from kiroshi.evaluation.scores import write_scores
from kiroshi.patchcore.training import load_patchcore
from kiroshi.pipeline import MANIFEST_NAME, fingerprint, should_skip_step, write_manifest
from kiroshi.tracking import mlflow_run, run_name

logger = logging.getLogger(__name__)


def _load_anomalib(cfg: DictConfig) -> AnomalyModel:
    from kiroshi.baselines.anomalib_patchcore import load_anomalib  # optional dependency

    return load_anomalib(cfg)


MODELS: dict[str, Callable[[DictConfig], AnomalyModel]] = {
    "dummy": lambda cfg: RandomModel(cfg.seed),
    "patchcore": load_patchcore,
    "patchcore_raw": load_patchcore,
    "anomalib_patchcore": _load_anomalib,
}


def scores_root(cfg: DictConfig) -> Path:
    return Path(cfg.paths.output_dir) / ("scores_debug" if cfg.debug else "scores")


def run_scoring(cfg: DictConfig, fit_seconds: float | None = None) -> list[Path]:
    """Score the requested splits. `fit_seconds` is only logged, next to the scoring time."""
    if cfg.model.name not in MODELS:
        raise ValueError(f"Unknown model '{cfg.model.name}', expected one of {sorted(MODELS)}")
    if cfg.model.checkpoint is not None and len(cfg.data.categories) > 1:
        raise ValueError("model.checkpoint is a single file: score one category at a time")
    frames = load_frames(cfg)
    written = []
    for category in cfg.data.categories:
        category_frames = {split: frames[category, split] for split in cfg.split}
        written += _score_category(cfg, category, category_frames, fit_seconds)
    return written


def load_frames(cfg: DictConfig) -> dict[tuple[str, str], pd.DataFrame]:
    """Load every split of every category, so a sealed test stops a step before it computes."""
    return {
        (category, split): load_split(category, [split], Path(cfg.paths.splits_dir))
        for category in cfg.data.categories
        for split in cfg.split
    }


def _score_category(
    cfg: DictConfig, category: str, frames: dict[str, pd.DataFrame], fit_seconds: float | None
) -> list[Path]:
    name = run_name(cfg.experiment.method, category, cfg.seed)
    todo = {}
    for split, frame in frames.items():
        frame = take_fraction(frame, data_fraction(cfg))
        step_cfg = category_config(cfg, category, split)
        inputs = _inputs_fingerprint(cfg, frame)
        output_dir = scores_root(cfg) / name / split
        if not should_skip_step(output_dir, step_cfg, inputs):
            todo[split] = (frame, step_cfg, inputs, output_dir)
    if not todo:
        return []

    category_cfg = category_config(cfg, category, *todo)
    run = (
        mlflow_run(category_cfg, cfg.experiment.mlflow_experiment, name)
        if cfg.tracking.enabled
        else nullcontext()
    )
    written = []
    with run:
        model = MODELS[cfg.model.name](cfg)
        for frame, step_cfg, inputs, output_dir in todo.values():
            (output_dir / MANIFEST_NAME).unlink(missing_ok=True)
            dataset = MVTecDataset(
                frame,
                Path(cfg.paths.mvtec_root),
                cfg.data.image_size,
                cfg.data.crop_size,
                return_mask=False,
            )
            loader = DataLoader(
                dataset, batch_size=cfg.data.batch_size, num_workers=cfg.data.num_workers
            )
            write_scores(output_dir, *score_images(model, loader))
            write_manifest(output_dir, step_cfg, inputs)
            logger.info("%s: %d images scored", output_dir, len(frame))
            written.append(output_dir)

        if cfg.tracking.enabled:
            if fit_seconds is not None:
                mlflow.log_metric("fit_seconds", fit_seconds)
            for output_dir in written:
                mlflow.log_artifacts(str(output_dir), artifact_path=f"scores/{output_dir.name}")
    return written


@torch.no_grad()
def score_images(model: AnomalyModel, loader: DataLoader) -> tuple[pd.DataFrame, np.ndarray]:
    columns: dict[str, list] = {"image_path": [], "label": [], "defect_type": [], "score": []}
    maps = []
    for batch in loader:
        batch_scores, batch_maps = model.predict(batch["image"])
        columns["image_path"] += batch["path"]
        columns["label"] += batch["label"].tolist()
        columns["defect_type"] += batch["defect_type"]
        columns["score"] += batch_scores.cpu().tolist()
        maps.append(batch_maps.cpu().numpy())
    return pd.DataFrame(columns), np.concatenate(maps)


def _inputs_fingerprint(cfg: DictConfig, frame: pd.DataFrame) -> str:
    root = Path(cfg.paths.mvtec_root)
    images = fingerprint(root / path for path in frame["image_path"])
    if cfg.model.checkpoint is None:
        return images
    return images + fingerprint([Path(cfg.model.checkpoint)], content=True)
