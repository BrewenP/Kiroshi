from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.errors import ConfigCompositionException
from omegaconf import OmegaConf

from kiroshi.config import DEBUG_FRACTION, data_fraction, register_configs

CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")


def load(overrides: list[str]):
    register_configs()
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        return compose(config_name="config", overrides=overrides)


def test_default_config_is_complete() -> None:
    cfg = load([])
    assert cfg.experiment.name == "dummy"
    assert len(cfg.data.categories) == 15
    assert OmegaConf.missing_keys(cfg) == set()


@pytest.mark.parametrize("data", ["metal_nut", "screw", "mvtec_all"])
@pytest.mark.parametrize("paths", ["local", "kaggle"])
def test_groups_compose(data: str, paths: str) -> None:
    cfg = load([f"data={data}", f"paths={paths}", "tracking=offline"])
    assert cfg.data.name == data
    assert cfg.paths.name == paths
    assert not cfg.tracking.enabled


def test_unknown_key_fails() -> None:
    with pytest.raises(ConfigCompositionException):
        load(["data.not_a_key=1"])


def test_wrong_type_fails() -> None:
    with pytest.raises(ConfigCompositionException):
        load(["data.image_size=large"])


def test_debug_fraction() -> None:
    assert data_fraction(load([])) == 1.0
    assert data_fraction(load(["debug=true"])) == DEBUG_FRACTION


def test_env_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MVTEC_ROOT", "/somewhere/mvtec")
    assert load([]).paths.mvtec_root == "/somewhere/mvtec"
