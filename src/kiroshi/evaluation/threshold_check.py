"""Do the false rejects come from a small `val`, or from good test images that score higher?"""

import numpy as np

from kiroshi.metrics.auroc import image_auroc
from kiroshi.metrics.threshold import threshold_from_normals


def simulated_false_rejects(
    n_val: int, n_good: int, n_draws: int = 100_000, seed: int = 0
) -> np.ndarray:
    """False rejects per draw when `val` and the good test images follow the same distribution."""
    rng = np.random.default_rng(seed)
    thresholds = np.quantile(rng.standard_normal((n_draws, n_val)), 0.99, axis=1)
    good = rng.standard_normal((n_draws, n_good))
    return (good >= thresholds[:, None]).sum(axis=1)


def good_image_shift(
    val: np.ndarray, good: np.ndarray, n_draws: int = 10_000, seed: int = 0
) -> tuple[float, float]:
    """AUROC of the good test images against `val` (0.5: no shift), and its permutation p-value."""
    scores = np.concatenate([val, good])
    labels = np.repeat([0, 1], [len(val), len(good)])
    # With ranks, the AUROC only depends on the sum of the ranks of the good test images.
    ranks = (scores[:, None] > scores).sum(axis=1) + (scores[:, None] == scores).sum(axis=1) / 2
    draws = np.random.default_rng(seed).permuted(np.tile(ranks, (n_draws, 1)), axis=1)
    expected = len(good) * ranks.mean()
    gaps = np.abs(draws[:, : len(good)].sum(axis=1) - expected)
    observed = abs(ranks[labels == 1].sum() - expected)
    p_value = (1 + int((gaps >= observed - 1e-9).sum())) / (1 + n_draws)
    return image_auroc(scores, labels), p_value


def recalibrated_rates(
    good: np.ndarray, defective: np.ndarray, n_draws: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """Mean false reject and escape rates when half of the good test images set the threshold."""
    rng = np.random.default_rng(seed)
    half = len(good) // 2
    false_rejects, escapes = [], []
    for _ in range(n_draws):
        drawn = rng.permutation(good)
        threshold = threshold_from_normals(drawn[:half])
        false_rejects.append((drawn[half:] >= threshold).mean())
        escapes.append((defective < threshold).mean())
    return float(np.mean(false_rejects)), float(np.mean(escapes))
