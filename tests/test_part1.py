import json
from pathlib import Path

import pytest
import torch
from hydra.errors import ConfigCompositionException

from kiroshi import training
from kiroshi.data.mvtec import UNSEAL_ENV_VAR, SealedTestError
from kiroshi.evaluation import score
from kiroshi.evaluation.evaluate import run_evaluation
from kiroshi.evaluation.scores import read_scores
from kiroshi.experiments.part1 import run_part1
from kiroshi.patchcore.model import PatchCore

SMALL = (
    "experiment=part1",
    "data=bottle",
    "data.image_size=64",
    "model.params.backbone=resnet18",
    "model.params.pretrained=false",
)


@pytest.fixture(autouse=True)
def same_random_backbone(monkeypatch: pytest.MonkeyPatch) -> None:
    init = PatchCore.__init__

    def seeded_init(self, *args, **kwargs) -> None:
        torch.manual_seed(0)
        init(self, *args, **kwargs)

    monkeypatch.setattr(PatchCore, "__init__", seeded_init)


def test_part1_then_evaluation(make_cfg, tmp_path: Path) -> None:
    cfg = make_cfg(*SMALL, "model=patchcore", "split=[val,pool,test]")
    written = run_part1(cfg, tmp_path)
    assert [path.name for path in written] == ["val", "pool", "test"]
    # 9 training images of 8 x 8 patches, 10 % kept.
    bank = torch.load(tmp_path / "models" / "patchcore_bottle_s0" / "model.pt")["bank"]
    assert bank.shape == (57, 384)
    assert run_evaluation(cfg).is_file()


def test_both_variants_share_the_bank(make_cfg, tmp_path: Path, monkeypatch) -> None:
    val_dir, _ = run_part1(make_cfg(*SMALL, "model=patchcore"), tmp_path)
    monkeypatch.setattr(PatchCore, "fit", lambda *args: pytest.fail("the bank was rebuilt"))
    raw_dir, _ = run_part1(make_cfg(*SMALL, "model=patchcore_raw"), tmp_path)
    assert (val_dir.parent.name, raw_dir.parent.name) == (
        "patchcore_bottle_s0",
        "patchcore_raw_bottle_s0",
    )
    weighted, raw = read_scores(val_dir), read_scores(raw_dir)
    assert (weighted[0]["score"] < raw[0]["score"]).all()
    assert (weighted[1] == raw[1]).all()


def test_scoring_params_do_not_rebuild_the_bank(make_cfg, tmp_path: Path, monkeypatch) -> None:
    run_part1(make_cfg(*SMALL, "model=patchcore"), tmp_path)
    assert run_part1(make_cfg(*SMALL, "model=patchcore"), tmp_path) == []
    fits = []
    monkeypatch.setattr(training, "write_manifest", lambda *args: fits.append(args))
    assert (
        len(run_part1(make_cfg(*SMALL, "model=patchcore", "model.params.sigma=2"), tmp_path)) == 2
    )
    assert fits == []
    run_part1(make_cfg(*SMALL, "model=patchcore", "model.params.coreset_ratio=0.2"), tmp_path)
    assert len(fits) == 1


def test_sealed_test_stops_before_the_bank_is_built(make_cfg, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv(UNSEAL_ENV_VAR, raising=False)
    with pytest.raises(SealedTestError):
        run_part1(
            make_cfg(*SMALL, "model=patchcore", "data=metal_nut", "split=[val,test]"), tmp_path
        )
    assert not (tmp_path / "models").exists()


def test_runs_are_named_after_the_variant(make_cfg, mlflow_uri: str, tmp_path: Path) -> None:
    tracking = ("tracking=mlflow", f"tracking.tracking_uri={mlflow_uri}")
    run_part1(make_cfg(*SMALL, *tracking, "model=patchcore_raw", "split=[val]"), tmp_path)
    names = [path.read_text() for path in (tmp_path / "mlruns").rglob("tags/mlflow.runName")]
    assert names == ["patchcore_raw_bottle_s0"]
    (fit_seconds,) = (tmp_path / "mlruns").rglob("metrics/fit_seconds")
    assert float(fit_seconds.read_text().split()[1]) > 0


def test_model_errors(make_cfg, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="part1 needs model=patchcore"):
        run_part1(make_cfg("experiment=part1", "model=dummy"), tmp_path)
    with pytest.raises(ValueError, match=r"needs model\.checkpoint"):
        score.run_scoring(make_cfg(*SMALL, "model=patchcore"))
    with pytest.raises(ValueError, match="one category at a time"):
        score.run_scoring(make_cfg("data.categories=[bottle,screw]", "model.checkpoint=x.pt"))


@pytest.mark.parametrize("override", ["model.params.sigmaa=2", "model.params.n_neighbors=many"])
def test_wrong_params_fail(make_cfg, override: str) -> None:
    with pytest.raises(ConfigCompositionException):
        make_cfg("model=patchcore", override)


def test_manifest_records_the_variant(make_cfg, tmp_path: Path) -> None:
    val_dir, _ = run_part1(make_cfg(*SMALL, "model=patchcore_raw"), tmp_path)
    config = json.loads((val_dir / "_manifest.json").read_text())["config"]
    assert config["experiment"]["method"] == "patchcore_raw"
    assert config["model"]["params"]["reweight"] is False
