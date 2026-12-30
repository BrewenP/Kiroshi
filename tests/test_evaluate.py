import pandas as pd
import pytest

from kiroshi.data.mvtec import UNSEAL_ENV_VAR
from kiroshi.evaluation import score
from kiroshi.evaluation.evaluate import run_evaluation, scopes
from kiroshi.evaluation.scores import SCORES_NAME
from kiroshi.pipeline import MANIFEST_NAME


def test_random_scores_end_to_end(make_cfg) -> None:
    score.run_scoring(make_cfg())
    metrics = pd.read_csv(run_evaluation(make_cfg()))
    assert metrics["scope"].tolist() == ["all", "all_but_flip", "bent", "color", "flip", "scratch"]
    assert set(metrics["eval_set"]) == {"val+pool"}
    assert set(metrics["n_good"]) == {22}
    for name in ("image_auroc", "pixel_auroc", "pixel_ap", "aupro", "escape_rate", "threshold"):
        assert (metrics[f"{name}_low"] <= metrics[f"{name}_high"]).all()
    assert metrics["pixel_auroc"].between(0.45, 0.55).all()


def test_flip_scope_is_for_metal_nut_only() -> None:
    scores = pd.DataFrame({"label": [0, 1], "defect_type": ["good", "thread_top"]})
    assert list(scopes("screw", scores)) == ["all", "thread_top"]


@pytest.mark.parametrize(
    ("category", "eval_set", "n_good", "n_defective"),
    # `pool` belongs to the official test, except for the core categories.
    [("bottle", "pool+test", 3, 6), ("metal_nut", "test", 22, 64)],
)
def test_perfect_model_on_the_unsealed_test(
    make_cfg, monkeypatch, category: str, eval_set: str, n_good: int, n_defective: int
) -> None:
    monkeypatch.setenv(UNSEAL_ENV_VAR, "1")
    cfg = make_cfg("split=[val,pool,test]", f"data={category}")
    for folder in score.run_scoring(cfg):
        scores = pd.read_csv(folder / SCORES_NAME)
        scores["score"] = scores["label"].astype(float)
        scores.to_csv(folder / SCORES_NAME, index=False)
    row = pd.read_csv(run_evaluation(cfg)).iloc[0]
    assert row["eval_set"] == eval_set
    assert (row["n_good"], row["n_defective"]) == (n_good, n_defective)
    assert row["image_auroc"] == row["image_auroc_low"] == 1


def test_only_the_requested_categories_are_evaluated(make_cfg) -> None:
    score.run_scoring(make_cfg())
    score.run_scoring(make_cfg("data=bottle"))
    metrics = pd.read_csv(run_evaluation(make_cfg("data=bottle")))
    assert set(metrics["category"]) == {"bottle"}


def test_evaluation_needs_finished_scores(make_cfg) -> None:
    cfg = make_cfg()
    with pytest.raises(FileNotFoundError, match=r"run score\.py first"):
        run_evaluation(cfg)
    _, pool_dir = score.run_scoring(cfg)
    (pool_dir / MANIFEST_NAME).unlink()
    with pytest.raises(FileNotFoundError, match="unfinished"):
        run_evaluation(cfg)


def test_splits_scored_differently_are_rejected(make_cfg) -> None:
    score.run_scoring(make_cfg())
    score.run_scoring(make_cfg("split=[pool]", "+model.params.version=2"))
    with pytest.raises(ValueError, match="different configs"):
        run_evaluation(make_cfg())
