import logging
from pathlib import Path

import mlflow
import torch
from omegaconf import DictConfig

from kiroshi.pipeline import write_manifest
from kiroshi.tracking import mlflow_run, run_name
from kiroshi.utils.seed import seed_everything

logger = logging.getLogger(__name__)

DUMMY_IMAGE_SIZE = 64
DUMMY_BATCH = 8


def dummy_metrics(seed: int) -> dict[str, float]:
    seed_everything(seed)
    images = torch.rand(DUMMY_BATCH, 3, DUMMY_IMAGE_SIZE, DUMMY_IMAGE_SIZE)
    return {
        "dummy_mean": float(images.mean()),
        "dummy_std": float(images.std()),
        "cuda_available": float(torch.cuda.is_available()),
        "cuda_device_count": float(torch.cuda.device_count()),
    }


def run_dummy(cfg: DictConfig, output_dir: Path) -> dict[str, float]:
    metrics = dummy_metrics(cfg.seed)
    logger.info("Dummy metrics: %s", metrics)
    write_manifest(output_dir, cfg, inputs_fingerprint="none")
    if cfg.tracking.enabled:
        name = run_name(cfg.experiment.method, cfg.data.name, cfg.seed)
        with mlflow_run(cfg, cfg.experiment.mlflow_experiment, name):
            mlflow.log_metrics(metrics)
            if torch.cuda.is_available():
                mlflow.set_tag("gpu", torch.cuda.get_device_name(0))
    return metrics
