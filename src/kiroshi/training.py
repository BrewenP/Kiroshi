import logging
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from kiroshi.config import data_fraction
from kiroshi.data.mvtec import MVTecDataset, load_split, take_fraction
from kiroshi.evaluation.protocol import AnomalyModel
from kiroshi.pipeline import MANIFEST_NAME, fingerprint, should_skip_step, write_manifest
from kiroshi.tracking import run_name

logger = logging.getLogger(__name__)

MODEL_NAME = "model.pt"


class SavableModel(AnomalyModel, Protocol):
    def save(self, path: Path) -> None: ...


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def checkpoint_path(cfg: DictConfig, model_name: str) -> Path:
    root = Path(cfg.paths.output_dir) / ("models_debug" if cfg.debug else "models")
    return root / run_name(model_name, cfg.data.name, cfg.seed) / MODEL_NAME


def train_once(
    cfg: DictConfig,
    model_name: str,
    params: dict,
    build_model: Callable[[], SavableModel],
) -> Path:
    """Fit and save the model of one category, unless it is already up to date.

    `params` are the settings that change the trained model: a new value trains it again.
    """
    path = checkpoint_path(cfg, model_name)
    root = Path(cfg.paths.mvtec_root)
    frame = load_split(cfg.data.name, ["train"], Path(cfg.paths.splits_dir))
    frame = take_fraction(frame, data_fraction(cfg))
    inputs = fingerprint(root / image for image in frame["image_path"])
    model_cfg = OmegaConf.create(
        {
            "category": cfg.data.name,
            "seed": cfg.seed,
            "image_size": cfg.data.image_size,
            "crop_size": cfg.data.crop_size,
            **params,
        }
    )
    if path.is_file() and should_skip_step(path.parent, model_cfg, inputs):
        return path

    (path.parent / MANIFEST_NAME).unlink(missing_ok=True)
    dataset = MVTecDataset(frame, root, cfg.data.image_size, cfg.data.crop_size, return_mask=False)
    loader = DataLoader(dataset, batch_size=cfg.data.batch_size, num_workers=cfg.data.num_workers)
    model = build_model()
    model.fit(loader)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)
    write_manifest(path.parent, model_cfg, inputs)
    logger.info("%s: fitted on %d images", path, len(frame))
    return path


def required_checkpoint(cfg: DictConfig) -> Path:
    if cfg.model.checkpoint is None:
        raise ValueError(
            f"{cfg.model.name} needs model.checkpoint: run train.py experiment=part1 first"
        )
    return Path(cfg.model.checkpoint)
