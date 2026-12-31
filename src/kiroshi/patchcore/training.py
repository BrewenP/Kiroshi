from pathlib import Path

from omegaconf import DictConfig

from kiroshi.patchcore.model import PatchCore
from kiroshi.training import default_device, required_checkpoint, train_once


def train_patchcore(cfg: DictConfig) -> Path:
    """Fill and save the memory bank of one category."""
    params = cfg.model.params
    # One bank for `patchcore` and `patchcore_raw`: the other settings only act at scoring time.
    bank_params = {name: params[name] for name in ("backbone", "pretrained", "coreset_ratio")}
    return train_once(
        cfg,
        "patchcore",
        bank_params,
        lambda: PatchCore(**params, seed=cfg.seed, device=default_device()),
    )


def load_patchcore(cfg: DictConfig) -> PatchCore:
    model = PatchCore.load(required_checkpoint(cfg), device=default_device())
    model.n_neighbors = cfg.model.params.n_neighbors
    model.sigma = cfg.model.params.sigma
    model.reweight = cfg.model.params.reweight
    return model
