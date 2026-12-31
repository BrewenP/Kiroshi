from pathlib import Path

import pandas as pd

from kiroshi.evaluation.report import (
    part1_table,
    replace_section,
    reweighting_table,
    seeds_table,
    threshold_table,
)

RESULTS = Path(__file__).resolve().parents[1] / "results"
# The mean is left out for metal_nut and screw: two categories, on a development set.
TABLES = {"test": True, "val_pool": False}


def main() -> None:
    report = RESULTS / "part1.md"
    text = report.read_text(encoding="utf-8")
    for name, with_mean in TABLES.items():
        metrics = pd.read_csv(RESULTS / "part1" / f"metrics_{name}.csv")
        text = replace_section(text, name, part1_table(metrics, with_mean))
    metrics = pd.read_csv(RESULTS / "part1" / "metrics_seeds.csv")
    text = replace_section(text, "seeds", seeds_table(metrics))
    scores = pd.read_csv(RESULTS / "part1" / "image_scores.csv")
    text = replace_section(text, "threshold", threshold_table(scores))
    text = replace_section(text, "reweighting", reweighting_table(scores))
    report.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
