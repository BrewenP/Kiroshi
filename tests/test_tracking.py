import subprocess
from pathlib import Path

import mlflow
import pytest
from omegaconf import OmegaConf

from kiroshi import tracking
from kiroshi.experiments.dummy import dummy_metrics, run_dummy
from kiroshi.tracking import (
    TrackingConfigError,
    git_is_dirty,
    git_sha,
    mlflow_run,
    run_name,
    run_tags,
)


def make_cfg(tracking_uri: str | None = None, enabled: bool = True):
    return OmegaConf.create(
        {
            "seed": 1,
            "debug": False,
            "data": {"name": "screw", "categories": ["screw"]},
            "experiment": {
                "name": "dummy",
                "method": "dummy",
                "wp": "wp0",
                "mlflow_experiment": "kiroshi-test",
            },
            "tracking": {"enabled": enabled, "tracking_uri": tracking_uri},
        }
    )


def test_run_name() -> None:
    assert run_name("m3", "screw", 1) == "m3_screw_s1"


def test_git_sha_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KIROSHI_GIT_SHA", "deadbeef")
    assert git_sha() == "deadbeef"


def test_git_helpers_without_git(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args, **kwargs):
        raise OSError("git missing")

    monkeypatch.delenv("KIROSHI_GIT_SHA", raising=False)
    monkeypatch.setattr(subprocess, "run", fail)
    assert git_sha() == tracking.UNKNOWN_SHA
    assert git_is_dirty() is False


def test_run_tags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KIROSHI_GIT_SHA", "deadbeef")
    monkeypatch.delenv("KIROSHI_UNSEAL_TEST", raising=False)
    tags = run_tags(make_cfg())
    assert tags["git_sha"] == "deadbeef"
    assert tags["test_unsealed"] == "false"
    assert {"method", "category", "seed", "wp"} <= tags.keys()


def test_mlflow_run_logs_config_tags_and_duration(
    mlflow_uri: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KIROSHI_GIT_SHA", "deadbeef")
    with mlflow_run(make_cfg(mlflow_uri), "kiroshi-test", "dummy_screw_s1") as run:
        mlflow.log_metric("x", 1.0)
    logged = mlflow.get_run(run.info.run_id)
    assert logged.data.tags["git_sha"] == "deadbeef"
    assert logged.data.tags["mlflow.runName"] == "dummy_screw_s1"
    assert "duration_seconds" in logged.data.metrics
    artifacts = [a.path for a in mlflow.MlflowClient().list_artifacts(run.info.run_id)]
    assert "config.yaml" in artifacts


def test_dummy_metrics_are_seeded() -> None:
    assert dummy_metrics(0) == dummy_metrics(0)


def test_run_dummy(mlflow_uri: str, tmp_path: Path) -> None:
    metrics = run_dummy(make_cfg(mlflow_uri), tmp_path)
    assert (tmp_path / "_manifest.json").is_file()
    runs = mlflow.search_runs(experiment_names=["kiroshi-test"], output_format="list")
    assert runs[0].data.metrics["dummy_mean"] == pytest.approx(metrics["dummy_mean"])


def test_run_dummy_offline(tmp_path: Path) -> None:
    assert "dummy_mean" in run_dummy(make_cfg(enabled=False), tmp_path)


def test_mlflow_run_requires_tracking_uri() -> None:
    with (
        pytest.raises(TrackingConfigError, match="tracking=offline"),
        mlflow_run(make_cfg(tracking_uri=None), "kiroshi-test", "dummy_screw_s1"),
    ):
        pass
