from collections.abc import Callable

import numpy as np

Interval = tuple[float, float, float]


def bootstrap_ci(
    metric_fn: Callable[..., float],
    *arrays: np.ndarray,
    strata: np.ndarray | None = None,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Interval:
    size = len(arrays[0])
    if strata is None:
        strata = np.zeros(size)
    if any(len(array) != size for array in (*arrays, strata)):
        raise ValueError("All arrays must have the same length")
    draws = _stratified_draws(strata, n_resamples, seed)
    values = [metric_fn(*(array[draw] for array in arrays)) for draw in draws]
    low, high = np.quantile(values, [alpha / 2, 1 - alpha / 2])
    return float(metric_fn(*arrays)), float(low), float(high)


def paired_bootstrap_diff(
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    labels: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Interval:
    def difference(a: np.ndarray, b: np.ndarray, y: np.ndarray) -> float:
        return metric_fn(a, y) - metric_fn(b, y)

    return bootstrap_ci(
        difference,
        scores_a,
        scores_b,
        labels,
        strata=labels,
        n_resamples=n_resamples,
        alpha=alpha,
        seed=seed,
    )


def is_better(diff_ci: Interval) -> bool:
    _, low, _ = diff_ci
    return low > 0


def _stratified_draws(strata: np.ndarray, n_resamples: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(strata == value) for value in np.unique(strata)]
    return np.concatenate(
        [group[rng.integers(len(group), size=(n_resamples, len(group)))] for group in groups],
        axis=1,
    )
