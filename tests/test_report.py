import pandas as pd
import pytest

from kiroshi.evaluation.report import (
    part1_table,
    replace_section,
    reweighting_table,
    seeds_table,
    threshold_table,
)


def metrics(methods: tuple[str, ...] = ("patchcore", "patchcore_raw")) -> pd.DataFrame:
    rows = []
    for method in methods:
        for category, auroc in (("wood", 0.5), ("cable", 1.0)):
            for scope in ("all", "hole"):
                rows.append(
                    {
                        "method": method,
                        "category": category,
                        "scope": scope,
                        "n_good": 4,
                        "n_defective": 8,
                        "image_auroc": auroc if method == "patchcore" else 0.25,
                        "pixel_auroc": 0.9,
                        "pixel_ap": 0.8,
                        "aupro": 0.7,
                        "escape_rate": 0.125,
                        "false_reject_rate": 0.0,
                    }
                )
    return pd.DataFrame(rows)


def test_table_has_one_row_per_category_and_a_mean() -> None:
    lines = part1_table(metrics(), with_mean=True).splitlines()
    assert [line.split(" | ")[0] for line in lines[2:]] == ["| cable", "| wood", "| **mean**"]
    assert lines[3].startswith("| wood | 4 / 8 | 0.500 | 0.250 | 0.900 | 0.800 | 0.700 | 12.5% |")
    assert " 0.750 | 0.250 |" in lines[4]
    assert "mean" not in part1_table(metrics(), with_mean=False)


def test_table_needs_both_methods() -> None:
    with pytest.raises(ValueError, match="same categories"):
        part1_table(metrics(("patchcore",)), with_mean=True)


def test_seeds_table_shows_the_mean_and_the_spread() -> None:
    first = metrics(("patchcore",))
    second = first.assign(seed=1, image_auroc=first["image_auroc"] - 0.1)
    both = pd.concat([second, first.assign(seed=0)])
    rows = [line.split(" | ")[:3] for line in seeds_table(both).splitlines()[2:]]
    assert rows[:4] == [
        ["| cable", "0", "1.000"],
        ["| cable", "1", "0.900"],
        ["| cable", "mean", "0.950"],
        ["| cable", "max - min", "0.100"],
    ]
    assert len(rows) == 8


def image_scores() -> pd.DataFrame:
    groups = [("val", 0, 1.0), ("test", 0, 2.0), ("pool", 1, 9.0), ("test", 1, 8.0)]
    rows = [
        {"category": "wood", "split": split, "label": label, "patchcore": base + i / 10}
        for split, label, base in groups
        for i in range(6)
    ]
    return pd.DataFrame(rows).assign(patchcore_raw=lambda rows: rows["patchcore"])


def test_threshold_table_compares_val_with_the_good_test_images() -> None:
    row = threshold_table(image_scores()).splitlines()[2].split(" | ")
    assert row[:2] == ["| wood", "6 of 6 (100%)"]
    assert row[4] == "1.00"  # every good test image scores higher than val
    assert row[7] == "0% |"


def test_reweighting_table_is_zero_for_equal_scores() -> None:
    row = reweighting_table(image_scores()).splitlines()[2]
    assert row == "| wood | 0.0000 | 0.0000 to 0.0000 |"


def test_replace_section_keeps_the_rest() -> None:
    text = "before\n<!-- test -->\nold\n<!-- /test -->\nafter\n"
    new = replace_section(text, "test", "new")
    assert new == "before\n<!-- test -->\nnew\n<!-- /test -->\nafter\n"
    assert replace_section(new, "test", "new") == new
    with pytest.raises(ValueError, match="needs one"):
        replace_section(text, "missing", "new")
