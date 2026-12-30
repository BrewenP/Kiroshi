import logging
from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from kiroshi.config import data_fraction
from kiroshi.data.mvtec import MVTecDataset, load_split, take_fraction
from kiroshi.patchcore.model import PatchCore
from kiroshi.pipeline import MANIFEST_NAME, fingerprint, should_skip_step, write_manifest
from kiroshi.tracking import run_name

logger = logging.getLogger(__name__)

MODEL_NAME = "model.pt"


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def checkpoint_path(cfg: DictConfig) -> Path:
    # One bank for `patchcore` and `patchcore_raw`: reweighting only happens at scoring time.
    root = Path(cfg.paths.output_dir) / ("models_debug" if cfg.debug else "models")
    return root / run_name("patchcore", cfg.data.name, cfg.seed) / MODEL_NAME


def train_patchcore(cfg: DictConfig) -> Path:
    """Fill and save the memory bank of one category, unless it is already up to date."""
    path = checkpoint_path(cfg)
    root = Path(cfg.paths.mvtec_root)
    frame = load_split(cfg.data.name, ["train"], Path(cfg.paths.splits_dir))
    frame = take_fraction(frame, data_fraction(cfg))
    inputs = fingerprint(root / image for image in frame["image_path"])
    params = cfg.model.params
    bank_cfg = OmegaConf.create(
        {
            "category": cfg.data.name,
            "seed": cfg.seed,
            "image_size": cfg.data.image_size,
            "crop_size": cfg.data.crop_size,
            "backbone": params.backbone,
            "pretrained": params.pretrained,
            "coreset_ratio": params.coreset_ratio,
        }
    )
    if path.is_file() and should_skip_step(path.parent, bank_cfg, inputs):
        return path

    (path.parent / MANIFEST_NAME).unlink(missing_ok=True)
    dataset = MVTecDataset(frame, root, cfg.data.image_size, cfg.data.crop_size, return_mask=False)
    loader = DataLoader(dataset, batch_size=cfg.data.batch_size, num_workers=cfg.data.num_workers)
    model = PatchCore(**params, seed=cfg.seed, device=default_device())
    model.fit(loader)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)
    write_manifest(path.parent, bank_cfg, inputs)
    logger.info("%s: %d images, %d vectors kept", path, len(frame), len(model.bank))
    return path


def load_patchcore(cfg: DictConfig) -> PatchCore:
    if cfg.model.checkpoint is None:
        raise ValueError("PatchCore needs model.checkpoint: run train.py experiment=part1 first")
    model = PatchCore.load(Path(cfg.model.checkpoint), device=default_device())
    model.n_neighbors = cfg.model.params.n_neighbors
    model.sigma = cfg.model.params.sigma
    model.reweight = cfg.model.params.reweight
    return model
