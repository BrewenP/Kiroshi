import time
from pathlib import Path

import numpy as np
import pytest

from kiroshi.data.mvtec import UNSEAL_ENV_VAR, SealedTestError
from kiroshi.evaluation import score
from kiroshi.evaluation.random_model import RandomModel
from kiroshi.evaluation.scores import MAPS_NAME, SCORES_NAME, read_scores
from kiroshi.pipeline import MANIFEST_NAME


def test_scoring_writes_the_common_format(make_cfg, tmp_path: Path) -> None:
    val_dir, pool_dir = score.run_scoring(make_cfg())
    assert val_dir == tmp_path / "scores" / "dummy_metal_nut_s0" / "val"
    names = {MANIFEST_NAME, SCORES_NAME, MAPS_NAME}
    assert {path.name for path in pool_dir.iterdir()} == names
    scores, maps = read_scores(val_dir)
    assert len(scores) == 22
    assert maps.shape == (22, 64, 64)


def test_identical_scoring_is_skipped(make_cfg) -> None:
    assert len(score.run_scoring(make_cfg())) == 2
    assert score.run_scoring(make_cfg()) == []
    assert score.run_scoring(make_cfg("split=[val]")) == []
    assert len(score.run_scoring(make_cfg("+model.params.version=2"))) == 2


def test_new_checkpoint_is_scored_again(make_cfg, tmp_path: Path) -> None:
    checkpoint = tmp_path / "model.bin"
    cfg = make_cfg("split=[val]", f"model.checkpoint={checkpoint.as_posix()}")
    checkpoint.write_bytes(b"old")
    assert len(score.run_scoring(cfg)) == 1
    checkpoint.write_bytes(b"new")
    assert len(score.run_scoring(cfg)) == 1


def test_sealed_test_stops_before_the_model_is_loaded(make_cfg, monkeypatch, tmp_path) -> None:
    monkeypatch.delenv(UNSEAL_ENV_VAR, raising=False)
    monkeypatch.setitem(score.MODELS, "dummy", lambda cfg: pytest.fail("model was loaded"))
    with pytest.raises(SealedTestError):
        score.run_scoring(make_cfg("split=[val,test]"))
    assert not (tmp_path / "scores").exists()


def test_unknown_model(make_cfg) -> None:
    with pytest.raises(ValueError, match="Unknown model"):
        score.run_scoring(make_cfg("model.name=nope"))


def test_debug_scores_go_to_their_own_folder(make_cfg, tmp_path: Path) -> None:
    val_dir, _ = score.run_scoring(make_cfg("debug=true"))
    assert val_dir.parents[1] == tmp_path / "scores_debug"
    assert len(read_scores(val_dir)[0]) == 1


def test_scores_are_logged_to_mlflow(make_cfg, mlflow_uri: str, tmp_path: Path) -> None:
    score.run_scoring(make_cfg("tracking=mlflow", f"tracking.tracking_uri={mlflow_uri}"))
    logged = {path.parent.name for path in (tmp_path / "mlruns").rglob(SCORES_NAME)}
    assert logged == {"val", "pool"}


def test_duration_covers_the_scoring(
    make_cfg, mlflow_uri: str, tmp_path: Path, monkeypatch
) -> None:
    score_images = score.score_images

    def slow_score_images(*args):
        time.sleep(0.3)
        return score_images(*args)

    monkeypatch.setattr(score, "score_images", slow_score_images)
    score.run_scoring(make_cfg("tracking=mlflow", f"tracking.tracking_uri={mlflow_uri}"))
    (duration,) = (tmp_path / "mlruns").rglob("metrics/duration_seconds")
    # Two splits; the file holds a timestamp, the value and a step.
    assert float(duration.read_text().split()[1]) >= 0.6


def test_random_model_is_seeded() -> None:
    images = np.zeros((2, 3, 8, 8))
    first, second = (RandomModel(3).predict(images)[0].tolist() for _ in range(2))
    assert first == second
