from dataclasses import dataclass, field
from typing import Any

from hydra.core.config_store import ConfigStore
from omegaconf import MISSING, DictConfig, OmegaConf


@dataclass
class PathsConfig:
    name: str = MISSING
    mvtec_root: str = MISSING
    dtd_root: str = MISSING
    data_dir: str = MISSING
    splits_dir: str = "splits"
    output_dir: str = MISSING


@dataclass
class DataConfig:
    name: str = MISSING
    categories: list[str] = MISSING
    image_size: int = 256
    crop_size: int | None = None
    batch_size: int = 32
    num_workers: int = 0
    fraction: float = 1.0


@dataclass
class ModelConfig:
    name: str = MISSING
    checkpoint: str | None = None
    params: Any = field(default_factory=dict)


@dataclass
class PatchCoreParams:
    backbone: str = "wide_resnet50_2.racm_in1k"
    pretrained: bool = True
    coreset_ratio: float = 0.1
    n_neighbors: int = 9
    sigma: float = 4.0
    reweight: bool = True


@dataclass
class PatchCoreConfig(ModelConfig):
    params: PatchCoreParams = field(default_factory=PatchCoreParams)


@dataclass
class AnomalibPatchcoreParams:
    backbone: str = "wide_resnet50_2"
    pretrained: bool = True
    coreset_ratio: float = 0.1
    n_neighbors: int = 9


@dataclass
class AnomalibPatchcoreConfig(ModelConfig):
    params: AnomalibPatchcoreParams = field(default_factory=AnomalibPatchcoreParams)


@dataclass
class ExperimentConfig:
    name: str = MISSING
    method: str = MISSING
    wp: str = MISSING  # project stage, stored in the manifests and tags of existing runs
    mlflow_experiment: str = MISSING


@dataclass
class TrackingConfig:
    enabled: bool = True
    tracking_uri: str | None = None


@dataclass
class KiroshiConfig:
    paths: PathsConfig = MISSING
    data: DataConfig = MISSING
    model: ModelConfig = MISSING
    experiment: ExperimentConfig = MISSING
    tracking: TrackingConfig = MISSING
    split: list[str] = field(default_factory=lambda: ["val", "pool"])
    seed: int = 0
    debug: bool = False


def register_configs() -> None:
    store = ConfigStore.instance()
    store.store(name="kiroshi_schema", node=KiroshiConfig)
    store.store(group="paths", name="paths_schema", node=PathsConfig)
    store.store(group="data", name="data_schema", node=DataConfig)
    store.store(group="model", name="model_schema", node=ModelConfig)
    store.store(group="model", name="patchcore_schema", node=PatchCoreConfig)
    store.store(group="model", name="anomalib_patchcore_schema", node=AnomalibPatchcoreConfig)
    store.store(group="experiment", name="experiment_schema", node=ExperimentConfig)
    store.store(group="tracking", name="tracking_schema", node=TrackingConfig)


DEBUG_FRACTION = 0.01


def data_fraction(cfg: Any) -> float:
    return DEBUG_FRACTION if cfg.debug else cfg.data.fraction


def category_config(cfg: DictConfig, category: str, *splits: str) -> DictConfig:
    overrides = {"data": {"name": category, "categories": [category]}, "split": list(splits)}
    merged = OmegaConf.merge(cfg, overrides)
    assert isinstance(merged, DictConfig)
    return merged
