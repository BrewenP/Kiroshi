from pathlib import Path

import pytest
import torch

from kiroshi.data.mvtec import UNSEAL_ENV_VAR, SealedTestError
from kiroshi.evaluation.evaluate import run_evaluation
from kiroshi.evaluation.scores import read_scores
from kiroshi.experiments.part1 import run_part1
from kiroshi.patchcore.model import PatchCore

pytest.importorskip("anomalib")

from kiroshi.baselines.anomalib_patchcore import AnomalibPatchCore

SMALL = (
    "experiment=part1",
    "data=bottle",
    "model=anomalib_patchcore",
    "model.params.backbone=resnet18",
    "model.params.pretrained=false",
)


def test_part1_then_evaluation(make_cfg, tmp_path: Path, monkeypatch) -> None:
    cfg = make_cfg(*SMALL, "split=[val,pool,test]")
    written = run_part1(cfg, tmp_path)
    assert [path.name for path in written] == ["val", "pool", "test"]
    scores, maps = read_scores(written[2])
    assert maps.shape == (len(scores), 64, 64)
    assert run_evaluation(cfg).is_file()

    monkeypatch.setattr(AnomalibPatchCore, "fit", lambda *args: pytest.fail("trained again"))
    assert run_part1(cfg, tmp_path) == []


def test_same_bank_gives_the_scores_of_our_patchcore(tmp_path: Path) -> None:
    torch.manual_seed(0)
    ours = PatchCore("resnet18", pretrained=False)
    ours.bank = torch.rand(60, 384)
    reference = AnomalibPatchCore("resnet18", pretrained=False)
    state = ours.extractor.model.state_dict()
    reference.module.model.feature_extractor.feature_extractor.load_state_dict(state)
    reference.module.model.memory_bank = ours.bank
    reference.module.model.eval()

    images = torch.randn(3, 3, 64, 64)
    for mine, theirs in zip(ours.predict(images), reference.predict(images), strict=True):
        assert torch.allclose(mine, theirs, rtol=1e-3)


def test_saved_model_keeps_its_bank(tmp_path: Path) -> None:
    model = AnomalibPatchCore("resnet18", pretrained=False, n_neighbors=5)
    model.module.model.memory_bank = torch.rand(20, 384)
    model.save(tmp_path / "model.pt")
    loaded = AnomalibPatchCore.load(tmp_path / "model.pt")
    assert loaded.settings == model.settings
    assert torch.equal(loaded.module.model.memory_bank, model.module.model.memory_bank)


def test_sealed_test_stops_before_training(make_cfg, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv(UNSEAL_ENV_VAR, raising=False)
    with pytest.raises(SealedTestError):
        run_part1(make_cfg(*SMALL, "data=screw", "split=[val,test]"), tmp_path)
    assert not (tmp_path / "models").exists()
