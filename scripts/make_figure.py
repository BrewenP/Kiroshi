"""Draws the examples of the README. The maps come from the Hugging Face repository."""

import logging
from pathlib import Path

import hydra
import numpy as np
import pandas as pd

from kiroshi.cli import CONFIG_NAME, CONFIG_PATH, prepare
from kiroshi.config import KiroshiConfig
from kiroshi.evaluation.figure import Case, draw_examples, pick_example
from kiroshi.evaluation.scores import MAPS_NAME

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
CASES = [
    Case("hazelnut", "hole", True, "hazelnut, hole\ndetected"),
    Case("leather", "cut", True, "leather, cut\ndetected"),
    Case("zipper", "broken_teeth", True, "zipper, broken teeth\ndetected"),
    Case("cable", "cable_swap", False, "cable, swapped wires\nMISSED"),
    Case("wood", "good", True, "wood, good part\nWRONGLY REJECTED"),
]

prepare()


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name=CONFIG_NAME)
def main(cfg: KiroshiConfig) -> None:
    scores = pd.read_csv(ROOT / "results" / "part1" / "image_scores.csv")
    examples, maps = [], []
    for case in CASES:
        example = pick_example(scores, case)
        run = f"patchcore_{case.category}_s0"
        with np.load(Path(cfg.paths.output_dir) / "scores" / run / example.split / MAPS_NAME) as f:
            maps.append(f[example.image_path].astype(np.float32))
        examples.append(example)
        logger.info("%s: %s (%s)", case.category, example.image_path, example.split)
    output = ROOT / "docs" / "images" / "part1_examples.jpg"
    draw_examples(examples, maps, Path(cfg.paths.mvtec_root), output)
    logger.info("Figure written to %s", output)


if __name__ == "__main__":
    main()
