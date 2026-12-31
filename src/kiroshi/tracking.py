import logging
import os
import subprocess
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import mlflow
from omegaconf import DictConfig, OmegaConf

from kiroshi.data.mvtec import is_test_unsealed

logger = logging.getLogger(__name__)

GIT_SHA_ENV_VAR = "KIROSHI_GIT_SHA"
UNKNOWN_SHA = "unknown"


class TrackingConfigError(RuntimeError):
    pass


def git_sha() -> str:
    if sha := os.environ.get(GIT_SHA_ENV_VAR):
        return sha
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return UNKNOWN_SHA
    return result.stdout.strip()


def git_is_dirty() -> bool:
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return False
    return bool(result.stdout.strip())


def run_tags(cfg: DictConfig) -> dict[str, str]:
    category = ",".join(cfg.data.categories)
    return {
        "git_sha": git_sha(),
        "git_dirty": str(git_is_dirty()).lower(),
        "method": cfg.experiment.method,
        "category": category,
        "seed": str(cfg.seed),
        "wp": cfg.experiment.wp,
        "test_unsealed": str(is_test_unsealed()).lower(),
        "debug": str(cfg.debug).lower(),
    }


def run_name(method: str, category: str, seed: int) -> str:
    return f"{method}_{category}_s{seed}"


@contextmanager
def mlflow_run(cfg: DictConfig, experiment: str, run_name: str) -> Iterator[mlflow.ActiveRun]:
    if not cfg.tracking.tracking_uri:
        raise TrackingConfigError(
            "Tracking is enabled but tracking.tracking_uri is empty: "
            "set it to a folder or a server, or run with tracking=offline"
        )
    # MLflow 3 refuses to write runs to a plain folder without this.
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(cfg.tracking.tracking_uri)
    mlflow.set_experiment(experiment)
    start = time.perf_counter()
    with mlflow.start_run(run_name=run_name, tags=run_tags(cfg)) as run:
        logger.info("MLflow run %s started in %s", run.info.run_id, experiment)
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "config.yaml"
            config_path.write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")
            mlflow.log_artifact(str(config_path))
        try:
            yield run
        finally:
            mlflow.log_metric("duration_seconds", time.perf_counter() - start)
