import numpy as np


def threshold_from_normals(val_scores: np.ndarray, q: float = 0.99) -> float:
    if val_scores.size == 0:
        raise ValueError("Cannot set a threshold without good images")
    return float(np.quantile(val_scores, q))


def operating_point(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict[str, float]:
    defective = labels.astype(bool)
    rejected = scores >= threshold
    caught = int((rejected & defective).sum())
    recall = _ratio(caught, int(defective.sum()))
    return {
        "escape_rate": 1 - recall,
        "false_reject_rate": _ratio(int((rejected & ~defective).sum()), int((~defective).sum())),
        "recall": recall,
        "precision": _ratio(caught, int(rejected.sum())),
    }


def _ratio(part: int, total: int) -> float:
    return part / total if total else float("nan")
