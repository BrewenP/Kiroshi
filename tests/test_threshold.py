import math

import numpy as np
import pytest

from kiroshi.metrics.threshold import operating_point, threshold_from_normals


def test_threshold_is_the_interpolated_quantile() -> None:
    assert threshold_from_normals(np.arange(101)) == pytest.approx(99)
    # 22 images: position 0.99 * 21 = 20.79, between the two highest scores.
    assert threshold_from_normals(np.arange(22)) == pytest.approx(20.79)


def test_threshold_needs_scores() -> None:
    with pytest.raises(ValueError, match="without good images"):
        threshold_from_normals(np.array([]))


def test_operating_point_computed_by_hand() -> None:
    scores = np.array([0.1, 0.2, 0.3, 0.6, 0.4, 0.7, 0.8, 0.9])
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    assert operating_point(scores, labels, 0.5) == pytest.approx(
        {"escape_rate": 1 / 4, "false_reject_rate": 1 / 4, "recall": 3 / 4, "precision": 3 / 4}
    )


def test_score_equal_to_threshold_is_rejected() -> None:
    point = operating_point(np.array([0.5, 0.5]), np.array([0, 1]), 0.5)
    assert point["false_reject_rate"] == 1
    assert point["escape_rate"] == 0


def test_undefined_rates_are_nan() -> None:
    scores = np.array([0.1, 0.9])
    no_defect = operating_point(scores, np.array([0, 0]), 0.5)
    assert math.isnan(no_defect["recall"])
    assert math.isnan(no_defect["escape_rate"])
    assert math.isnan(operating_point(scores, np.array([1, 1]), 0.5)["false_reject_rate"])
    assert math.isnan(operating_point(scores, np.array([0, 1]), 2.0)["precision"])
