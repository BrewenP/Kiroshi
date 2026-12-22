import time

import numpy as np
import pytest

from kiroshi.metrics.auroc import image_auroc
from kiroshi.metrics.bootstrap import bootstrap_ci, is_better, paired_bootstrap_diff
from kiroshi.metrics.threshold import threshold_from_normals

RNG = np.random.default_rng(0)
LABELS = np.repeat([0, 1], [80, 120])
GOOD_MODEL = RNG.normal(size=200) + 1.5 * LABELS
WEAK_MODEL = RNG.normal(size=200) + 0.2 * LABELS


def test_center_is_the_full_sample_metric() -> None:
    value, low, high = bootstrap_ci(image_auroc, GOOD_MODEL, LABELS, strata=LABELS)
    assert value == image_auroc(GOOD_MODEL, LABELS)
    assert low < value < high


def test_seed_makes_it_deterministic() -> None:
    def run(seed: int) -> tuple[float, float, float]:
        return bootstrap_ci(np.mean, GOOD_MODEL, n_resamples=50, seed=seed)

    assert run(0) == run(0)
    assert run(0) != run(1)


def test_constant_metric_gives_a_single_point() -> None:
    assert bootstrap_ci(np.mean, np.full(30, 2.0)) == (2.0, 2.0, 2.0)


def test_strata_keep_their_size() -> None:
    assert bootstrap_ci(np.sum, LABELS, strata=LABELS) == (120, 120, 120)
    _, low, high = bootstrap_ci(np.sum, LABELS)
    assert low < 120 < high


def test_interval_matches_theory_for_a_mean() -> None:
    sample = np.random.default_rng(1).normal(size=400)
    _, low, high = bootstrap_ci(np.mean, sample, n_resamples=4000)
    expected = 2 * 1.96 * sample.std() / np.sqrt(len(sample))
    assert high - low == pytest.approx(expected, rel=0.05)


def test_threshold_interval() -> None:
    scores = np.random.default_rng(0).normal(size=22)
    value, low, high = bootstrap_ci(threshold_from_normals, scores)
    assert low < value <= high <= scores.max()


def test_thousand_auroc_resamples_are_fast() -> None:
    start = time.perf_counter()
    bootstrap_ci(image_auroc, GOOD_MODEL, LABELS, strata=LABELS)
    assert time.perf_counter() - start < 5


def test_lengths_must_match() -> None:
    with pytest.raises(ValueError, match="same length"):
        bootstrap_ci(image_auroc, GOOD_MODEL, LABELS[:-1])


def test_paired_difference_with_itself_is_zero() -> None:
    diff = paired_bootstrap_diff(image_auroc, LABELS, GOOD_MODEL, GOOD_MODEL)
    assert diff == (0, 0, 0)
    assert not is_better(diff)


def test_paired_difference_finds_the_better_model() -> None:
    a_minus_b = paired_bootstrap_diff(image_auroc, LABELS, LABELS.astype(float), WEAK_MODEL)
    b_minus_a = paired_bootstrap_diff(image_auroc, LABELS, WEAK_MODEL, LABELS.astype(float))
    assert is_better(a_minus_b)
    assert not is_better(b_minus_a)
    value, low, high = b_minus_a
    assert a_minus_b == pytest.approx((-value, -high, -low))
