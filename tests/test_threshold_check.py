import numpy as np
import pytest

from kiroshi.evaluation.threshold_check import (
    good_image_shift,
    recalibrated_rates,
    simulated_false_rejects,
)


def test_small_val_alone_gives_about_one_over_n_plus_one() -> None:
    rejects = simulated_false_rejects(n_val=25, n_good=19, n_draws=20_000)
    # The threshold is just under the highest of the 25 scores, hence slightly more than 1 / 26.
    assert 1 / 26 < rejects.mean() / 19 < 0.05


def test_shift_is_found_only_when_there_is_one() -> None:
    val = np.random.default_rng(0).normal(size=25)
    same = np.random.default_rng(1).normal(size=20)
    auroc, p_value = good_image_shift(val, same + 3)
    assert auroc > 0.95
    assert p_value < 0.001
    assert good_image_shift(val, val)[0] == pytest.approx(0.5)
    assert good_image_shift(val, val)[1] == 1


def test_recalibration_removes_a_shift() -> None:
    good = np.random.default_rng(0).normal(loc=10, size=40)
    false_rejects, escapes = recalibrated_rates(good, np.full(5, 100.0), n_draws=200)
    assert false_rejects < 0.15
    assert escapes == 0
