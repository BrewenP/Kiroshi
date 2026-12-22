from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kiroshi.evaluation.scores import MAPS_NAME, SCORES_NAME, read_scores, write_scores


def _scores(n: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "image_path": [f"screw/test/good/{i:03d}.png" for i in range(n)],
            "label": 0,
            "defect_type": "good",
            "score": np.random.default_rng(0).random(n),
        }
    )


def test_roundtrip(tmp_path: Path) -> None:
    scores = _scores(3)
    maps = np.random.default_rng(1).random((3, 16, 16), dtype=np.float32) * 50
    paths = write_scores(tmp_path, scores, maps)
    assert [path.name for path in paths] == [SCORES_NAME, MAPS_NAME]
    read, read_maps = read_scores(tmp_path)
    pd.testing.assert_frame_equal(read, scores)
    np.testing.assert_array_equal(read_maps, maps.astype(np.float16))


def test_maps_follow_the_order_of_the_scores(tmp_path: Path) -> None:
    maps = np.arange(3)[:, None, None] * np.ones((3, 4, 4))
    write_scores(tmp_path, _scores(3), maps)
    csv = tmp_path / SCORES_NAME
    pd.read_csv(csv).iloc[::-1].to_csv(csv, index=False)
    assert read_scores(tmp_path)[1][:, 0, 0].tolist() == [2, 1, 0]


def test_invalid_outputs(tmp_path: Path) -> None:
    maps = np.zeros((2, 4, 4))
    with pytest.raises(ValueError, match="3 scores for 2 maps"):
        write_scores(tmp_path, _scores(3), maps)
    with pytest.raises(ValueError, match="float16"):
        write_scores(tmp_path, _scores(2), maps + 1e5)
    with pytest.raises(ValueError, match="Duplicate"):
        write_scores(tmp_path, pd.concat([_scores(1), _scores(1)]), maps)


def test_mismatched_files(tmp_path: Path) -> None:
    write_scores(tmp_path, _scores(2), np.zeros((2, 4, 4)))
    _scores(1).to_csv(tmp_path / SCORES_NAME, index=False)
    with pytest.raises(ValueError, match="differ"):
        read_scores(tmp_path)
