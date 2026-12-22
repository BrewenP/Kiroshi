import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_script(name: str, *overrides: str, env: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / name), *overrides],
        capture_output=True,
        text=True,
        env=env,
        cwd=ROOT,
        check=False,
    )


def base_env() -> dict[str, str]:
    return {**os.environ, "MLFLOW_ALLOW_FILE_STORE": "true", "MLFLOW_DISABLE_TELEMETRY": "true"}


def test_make_splits_script(fake_mvtec: Path, tmp_path: Path) -> None:
    result = run_script(
        "make_splits.py",
        "data=screw",
        f"paths.mvtec_root={fake_mvtec}",
        f"paths.splits_dir={tmp_path / 'splits'}",
        f"paths.output_dir={tmp_path / 'outputs'}",
        env=base_env(),
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "splits" / "screw.csv").is_file()


def test_dummy_train_script(tmp_path: Path) -> None:
    env = {**base_env(), "MLFLOW_TRACKING_URI": (tmp_path / "mlruns").as_uri()}
    result = run_script(
        "train.py",
        "experiment=dummy",
        "data=screw",
        "debug=true",
        f"paths.output_dir={tmp_path / 'outputs'}",
        env=env,
    )
    assert result.returncode == 0, result.stderr
    assert list((tmp_path / "outputs").rglob("_manifest.json"))


def test_score_then_evaluate_scripts(
    fake_mvtec: Path, fake_splits_dir: Path, tmp_path: Path
) -> None:
    overrides = [
        "data=screw",
        "data.image_size=64",
        "tracking=offline",
        f"paths.mvtec_root={fake_mvtec}",
        f"paths.splits_dir={fake_splits_dir}",
        f"paths.output_dir={tmp_path / 'outputs'}",
    ]
    for name in ("score.py", "evaluate.py", "measure_crop_loss.py"):
        result = run_script(name, *overrides, env=base_env())
        assert result.returncode == 0, result.stderr
    assert (tmp_path / "outputs" / "metrics" / "val_pool" / "metrics.csv").is_file()
