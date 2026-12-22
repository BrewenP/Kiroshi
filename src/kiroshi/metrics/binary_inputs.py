import numpy as np
import torch


def to_binary_inputs(scores: np.ndarray, labels: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    if scores.shape != labels.shape:
        raise ValueError(f"Got scores {scores.shape} for labels {labels.shape}")
    if scores.size == 0:
        raise ValueError("Cannot rank an empty array")
    if not np.isfinite(scores).all():
        raise ValueError("Scores contain NaN or infinite values")
    positives = labels.astype(bool)
    if positives.all() or not positives.any():
        raise ValueError("Ranking metrics need both good and defective samples")
    target = torch.from_numpy(positives.ravel().astype(np.int64))
    return torch.from_numpy(_to_unit_range(scores.ravel())), target


def _to_unit_range(scores: np.ndarray) -> np.ndarray:
    # torchmetrics applies a sigmoid to scores outside [0, 1]; it saturates and creates ties.
    values = scores.astype(np.float64)
    values -= values.min()
    peak = values.max()
    return values / peak if peak > 0 else values
