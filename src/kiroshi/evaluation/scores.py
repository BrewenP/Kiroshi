from pathlib import Path

import numpy as np
import pandas as pd

SCORES_NAME = "scores.csv"
MAPS_NAME = "maps.npz"
SCORE_COLUMNS = ["image_path", "label", "defect_type", "score"]


def write_scores(output_dir: Path, scores: pd.DataFrame, maps: np.ndarray) -> list[Path]:
    if len(scores) != len(maps):
        raise ValueError(f"Got {len(scores)} scores for {len(maps)} maps")
    if scores["image_path"].duplicated().any():
        raise ValueError("Duplicate image paths")
    if np.abs(maps).max() > np.finfo(np.float16).max or not np.isfinite(maps).all():
        raise ValueError("Maps do not fit in float16")
    output_dir.mkdir(parents=True, exist_ok=True)
    scores_path, maps_path = output_dir / SCORES_NAME, output_dir / MAPS_NAME
    scores[SCORE_COLUMNS].to_csv(scores_path, index=False, lineterminator="\n")
    by_path = dict(zip(scores["image_path"], maps.astype(np.float16), strict=True))
    np.savez_compressed(maps_path, **by_path)  # pyright: ignore[reportArgumentType]
    return [scores_path, maps_path]


def read_scores(output_dir: Path) -> tuple[pd.DataFrame, np.ndarray]:
    scores = pd.read_csv(output_dir / SCORES_NAME)
    with np.load(output_dir / MAPS_NAME) as archive:
        if set(archive.files) != set(scores["image_path"]):
            raise ValueError(f"{SCORES_NAME} and {MAPS_NAME} differ in {output_dir}")
        maps = np.stack([archive[path] for path in scores["image_path"]])
    return scores, maps.astype(np.float32)
