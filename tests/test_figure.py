from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from kiroshi.evaluation.figure import Case, draw_examples, mask_path, pick_example


def scores() -> pd.DataFrame:
    rows = [("val", "good", f"wood/train/good/{i}.png", 1.0) for i in range(5)]
    rows += [("test", "hole", f"wood/test/hole/{i}.png", float(i)) for i in range(8)]
    columns = ["split", "defect_type", "image_path", "patchcore"]
    return pd.DataFrame(rows, columns=columns).assign(category="wood")


def test_the_middle_image_is_picked() -> None:
    # Threshold 1.0: images 1 to 7 are rejected, and 4 is in the middle.
    example = pick_example(scores(), Case("wood", "hole", True, "found"))
    assert (example.image_path, example.score) == ("wood/test/hole/4.png", 4.0)
    assert pick_example(scores(), Case("wood", "hole", False, "missed")).score == 0.0
    with pytest.raises(ValueError, match="No image"):
        pick_example(scores(), Case("wood", "good", True, "none"))


def test_mask_path() -> None:
    assert mask_path("wood/test/hole/004.png") == "wood/ground_truth/hole/004_mask.png"
    assert mask_path("wood/test/good/004.png") is None


def test_figure_is_written(tmp_path: Path) -> None:
    for name in ("test/hole/4.png", "ground_truth/hole/4_mask.png"):
        path = tmp_path / "wood" / name
        path.parent.mkdir(parents=True)
        Image.new("RGB", (32, 32)).save(path)
    example = pick_example(scores(), Case("wood", "hole", True, "found"))
    output = tmp_path / "figure.jpg"
    draw_examples([example], [np.ones((256, 256))], tmp_path, output)
    with Image.open(output) as figure:
        assert figure.width > 200
