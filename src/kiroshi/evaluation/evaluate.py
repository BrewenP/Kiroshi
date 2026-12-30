import logging
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import DictConfig
from PIL import Image

from kiroshi.data.categories import CORE_CATEGORIES, NON_GENERATABLE_DEFECTS
from kiroshi.data.mvtec import SEALED_SPLIT, load_split
from kiroshi.data.transforms import empty_mask, mask_to_tensor
from kiroshi.evaluation.score import scores_root
from kiroshi.evaluation.scores import MAPS_NAME, SCORES_NAME, read_scores
from kiroshi.metrics.aupro import aupro_from_counts
from kiroshi.metrics.auroc import image_auroc, pixel_auroc, pixel_auroc_from_counts
from kiroshi.metrics.average_precision import pixel_ap, pixel_ap_from_counts
from kiroshi.metrics.bootstrap import bootstrap_ci
from kiroshi.metrics.geometry import EVAL_SIZE, to_eval_geometry
from kiroshi.metrics.pixel_counts import count_pixels
from kiroshi.metrics.threshold import operating_point, threshold_from_normals
from kiroshi.pipeline import MANIFEST_NAME, fingerprint, write_manifest
from kiroshi.utils.io import read_json

logger = logging.getLogger(__name__)

METRICS_NAME = "metrics.csv"
OPERATING_METRICS = ("escape_rate", "false_reject_rate", "recall", "precision")


def run_evaluation(cfg: DictConfig) -> Path:
    root = scores_root(cfg)
    run_dirs = {
        run_dir: category
        for run_dir in sorted(path.parent for path in root.glob("*/val"))
        if (category := _run_config(run_dir, {"val"})["data"]["name"]) in cfg.data.categories
    }
    if not run_dirs:
        raise FileNotFoundError(f"No scores of the val split in {root}: run score.py first")

    rows, inputs = [], []
    for run_dir, category in run_dirs.items():
        eval_splits = _eval_splits(category, SEALED_SPLIT in cfg.split)
        rows += evaluate_run(cfg, run_dir, eval_splits)
        inputs += [
            run_dir / split / name
            for split in {"val", *eval_splits}
            for name in (SCORES_NAME, MAPS_NAME)
        ]
        logger.info("%s evaluated", run_dir.name)

    eval_name = SEALED_SPLIT if SEALED_SPLIT in cfg.split else "val_pool"
    output_dir = root.with_name(root.name.replace("scores", "metrics")) / eval_name
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / METRICS_NAME
    pd.DataFrame(rows).to_csv(output, index=False, lineterminator="\n")
    write_manifest(output_dir, cfg, fingerprint(inputs))
    return output


def _eval_splits(category: str, with_test: bool) -> list[str]:
    if not with_test:
        # The good images of `val` stand in for those of the test.
        return ["val", "pool"]
    # `pool` is kept apart for the generators of the core categories only: elsewhere,
    # `pool` and `test` together are the official test of MVTec AD.
    return [SEALED_SPLIT] if category in CORE_CATEGORIES else ["pool", SEALED_SPLIT]


def evaluate_run(cfg: DictConfig, run_dir: Path, eval_splits: list[str]) -> list[dict]:
    run_cfg = _run_config(run_dir, {"val", *eval_splits})
    category = run_cfg["data"]["name"]
    val_scores, _ = read_scores(run_dir / "val")
    threshold = bootstrap_ci(threshold_from_normals, val_scores["score"].to_numpy())

    parts = [read_scores(run_dir / split) for split in eval_splits]
    scores = pd.concat([part[0] for part in parts], ignore_index=True)
    split_df = load_split(category, eval_splits, Path(cfg.paths.splits_dir))
    masks = _load_masks(scores, split_df, Path(cfg.paths.mvtec_root))
    maps, masks = to_eval_geometry(np.concatenate([part[1] for part in parts]), masks)

    rows = []
    for scope, selected in scopes(category, scores).items():
        rows.append(
            {
                "method": run_cfg["experiment"]["method"],
                "category": category,
                "seed": run_cfg["seed"],
                "eval_set": "+".join(eval_splits),
                "scope": scope,
                **evaluate_scope(scores.loc[selected], maps[selected], masks[selected], threshold),
            }
        )
    return rows


def scopes(category: str, scores: pd.DataFrame) -> dict[str, np.ndarray]:
    types = scores["defect_type"].to_numpy()
    good = scores["label"].to_numpy() == 0
    excluded = np.isin(types, NON_GENERATABLE_DEFECTS.get(category, ()))
    selections = {"all": np.ones(len(scores), dtype=bool)}
    if excluded.any():
        selections["all_but_flip"] = ~excluded
    for defect_type in sorted(set(types[~good])):
        selections[defect_type] = good | (types == defect_type)
    return selections


def evaluate_scope(
    scores: pd.DataFrame,
    maps: np.ndarray,
    masks: np.ndarray,
    threshold: tuple[float, float, float],
) -> dict[str, float]:
    values, labels = scores["score"].to_numpy(), scores["label"].to_numpy()
    counts = count_pixels(maps, masks)
    images = np.arange(len(scores))
    intervals = {
        "threshold": threshold,
        "image_auroc": bootstrap_ci(image_auroc, values, labels, strata=labels),
        "pixel_auroc": (
            pixel_auroc(maps, masks),
            *bootstrap_ci(lambda i: pixel_auroc_from_counts(counts, i), images, strata=labels)[1:],
        ),
        "pixel_ap": (
            pixel_ap(maps, masks),
            *bootstrap_ci(lambda i: pixel_ap_from_counts(counts, i), images, strata=labels)[1:],
        ),
        "aupro": bootstrap_ci(lambda i: aupro_from_counts(counts, i), images, strata=labels),
    }
    for metric in OPERATING_METRICS:
        intervals[metric] = bootstrap_ci(
            lambda s, y, key=metric: operating_point(s, y, threshold[0])[key],
            values,
            labels,
            strata=labels,
        )
    row: dict[str, float] = {
        "n_good": int((labels == 0).sum()),
        "n_defective": int((labels == 1).sum()),
    }
    for name, (value, low, high) in intervals.items():
        row |= {name: value, f"{name}_low": low, f"{name}_high": high}
    return row


def _run_config(run_dir: Path, splits: set[str]) -> dict:
    manifests = [run_dir / split / MANIFEST_NAME for split in sorted(splits)]
    missing = [str(path) for path in manifests if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing or unfinished scores: {missing}")
    configs = [{**read_json(path)["config"], "split": None} for path in manifests]
    if any(config != configs[0] for config in configs):
        raise ValueError(f"The splits of {run_dir} were scored with different configs")
    return configs[0]


def _load_masks(scores: pd.DataFrame, split_df: pd.DataFrame, root: Path) -> np.ndarray:
    mask_paths = split_df.set_index("image_path")["mask_path"]
    masks = []
    for image_path in scores["image_path"]:
        mask_path = mask_paths.at[image_path]
        if not mask_path:
            masks.append(empty_mask(EVAL_SIZE, None))
            continue
        with Image.open(root / str(mask_path)) as mask:
            masks.append(mask_to_tensor(mask, EVAL_SIZE, None))
    return np.concatenate([mask.numpy() for mask in masks])
