from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from fake_mvtec import make_fake_category, make_fake_core_category
from kiroshi.config import register_configs
from kiroshi.data.splits import make_splits, write_splits

CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")


@pytest.fixture(scope="session")
def fake_mvtec(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("mvtec")
    for category in ("metal_nut", "screw"):
        make_fake_core_category(root, category)
    make_fake_category(root, "bottle", train_good=10, test_good=3, defects={"broken_large": 6})
    return root


@pytest.fixture(scope="session")
def fake_splits_dir(fake_mvtec: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    splits_dir = tmp_path_factory.mktemp("splits")
    for category in ("metal_nut", "screw", "bottle"):
        write_splits(make_splits(fake_mvtec, category), splits_dir / f"{category}.csv")
    return splits_dir


@pytest.fixture
def mlflow_uri(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    uri = (tmp_path / "mlruns").as_uri()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    return uri


@pytest.fixture
def make_cfg(fake_mvtec: Path, fake_splits_dir: Path, tmp_path: Path):
    register_configs()

    def make(*overrides: str) -> DictConfig:
        with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
            return compose(
                "config",
                overrides=[
                    "data=metal_nut",
                    "data.image_size=64",
                    "tracking=offline",
                    f"paths.mvtec_root={fake_mvtec.as_posix()}",
                    f"paths.splits_dir={fake_splits_dir.as_posix()}",
                    f"paths.output_dir={tmp_path.as_posix()}",
                    *overrides,
                ],
            )

    return make
