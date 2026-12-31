from collections.abc import Iterable

import numpy as np
import pandas as pd

from kiroshi.evaluation.threshold_check import (
    good_image_shift,
    recalibrated_rates,
    simulated_false_rejects,
)
from kiroshi.metrics.auroc import image_auroc
from kiroshi.metrics.bootstrap import paired_bootstrap_diff
from kiroshi.metrics.threshold import threshold_from_normals

METHODS = ("patchcore", "patchcore_raw")
# The two methods share their maps, so the pixel metrics are the same.
COLUMNS = {
    "image_auroc": "Image AUROC",
    "image_auroc_raw": "Image AUROC, raw",
    "pixel_auroc": "Pixel AUROC",
    "pixel_ap": "Pixel AP",
    "aupro": "AUPRO",
    "escape_rate": "Escaped",
    "escape_rate_raw": "Escaped, raw",
    "false_reject_rate": "False rejects",
    "false_reject_rate_raw": "False rejects, raw",
}
SEED_COLUMNS = {name: label for name, label in COLUMNS.items() if not name.endswith("_raw")}


def part1_table(metrics: pd.DataFrame, with_mean: bool) -> str:
    whole = metrics[metrics["scope"] == "all"].set_index("category").sort_index()
    ours, raw = (whole[whole["method"] == method] for method in METHODS)
    if ours.empty or not ours.index.equals(raw.index):
        raise ValueError(f"The methods {METHODS} do not cover the same categories")
    table = ours.join(raw.add_suffix("_raw"))

    rows = [
        [name, f"{row['n_good']} / {row['n_defective']}", *_cells(row, COLUMNS)]
        for name, row in table.iterrows()
    ]
    if with_mean:
        rows.append(["**mean**", "", *_cells(table[list(COLUMNS)].mean(), COLUMNS)])
    return _markdown(["Category", "Good / defective", *COLUMNS.values()], rows)


def seeds_table(metrics: pd.DataFrame) -> str:
    whole = metrics[metrics["scope"] == "all"].sort_values(["category", "seed"])
    rows = []
    for name, runs in whole.groupby("category"):
        values = runs[list(SEED_COLUMNS)]
        rows += [
            [name, seed, *_cells(row, SEED_COLUMNS)]
            for seed, (_, row) in zip(runs["seed"], values.iterrows(), strict=True)
        ]
        rows.append([name, "mean", *_cells(values.mean(), SEED_COLUMNS)])
        rows.append([name, "max - min", *_cells(values.max() - values.min(), SEED_COLUMNS)])
    return _markdown(["Category", "Seed", *SEED_COLUMNS.values()], rows)


def threshold_table(scores: pd.DataFrame) -> str:
    rows = []
    for name, images in scores.groupby("category"):
        val, good, defective = _score_groups(images)
        rejected = int((good >= threshold_from_normals(val)).sum())
        simulated = simulated_false_rejects(len(val), len(good))
        shift, p_value = good_image_shift(val, good)
        false_rejects, escapes = recalibrated_rates(good, defective)
        rows.append(
            [
                name,
                f"{rejected} of {len(good)} ({rejected / len(good):.0%})",
                f"{simulated.mean() / len(good):.1%}",
                _probability(float((simulated >= rejected).mean())),
                f"{shift:.2f}",
                _probability(p_value),
                f"{false_rejects:.0%}",
                f"{escapes:.0%}",
            ]
        )
    header = [
        "Category",
        "False rejects",
        "Expected from the size of `val`",
        "Probability of as many",
        "Shift",
        "p-value of the shift",
        "False rejects, recalibrated",
        "Escaped, recalibrated",
    ]
    return _markdown(header, rows)


def reweighting_table(scores: pd.DataFrame) -> str:
    rows = []
    for name, images in scores[scores["split"] != "val"].groupby("category"):
        ours, raw = (images[method].to_numpy() for method in METHODS)
        diff, low, high = paired_bootstrap_diff(image_auroc, images["label"].to_numpy(), ours, raw)
        # Adding 0.0 turns -0.0 into 0.0.
        cells = [f"{round(value, 4) + 0.0:.4f}" for value in (diff, low, high)]
        rows.append([name, cells[0], f"{cells[1]} to {cells[2]}"])
    return _markdown(["Category", "Reweighted - raw, image AUROC", "95 % interval"], rows)


def _score_groups(images: pd.DataFrame) -> list[np.ndarray]:
    is_val, is_good = images["split"] == "val", images["label"] == 0
    groups = (is_val, ~is_val & is_good, ~is_good)
    return [images.loc[group, METHODS[0]].to_numpy() for group in groups]


def _probability(value: float) -> str:
    return "< 0.001" if value < 0.001 else f"{value:.3f}"


def _markdown(header: list[str], rows: list[list]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(map(str, line)) + " |" for line in lines)


def _cells(row: pd.Series, columns: Iterable[str]) -> list[str]:
    return [
        f"{row[column]:.1%}" if "rate" in column else f"{row[column]:.3f}" for column in columns
    ]


def replace_section(text: str, name: str, content: str) -> str:
    start, end = f"<!-- {name} -->", f"<!-- /{name} -->"
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError(f"The report needs one {start} and one {end}")
    before, rest = text.split(start)
    after = rest.split(end)[1]
    return f"{before}{start}\n{content}\n{end}{after}"
