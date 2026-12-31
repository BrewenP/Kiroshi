"""The PatchCore of anomalib, trained on our images to check ours.

anomalib is an optional dependency (`baselines` extra): import this module only when needed.
"""

from pathlib import Path
from typing import Any

import torch
from anomalib.data import ImageBatch  # pyright: ignore[reportMissingImports]
from anomalib.models import Patchcore  # pyright: ignore[reportMissingImports]
from lightning.pytorch import Trainer  # pyright: ignore[reportMissingImports]
from omegaconf import DictConfig
from torch import Tensor
from torch.utils.data import DataLoader

from kiroshi.training import default_device, required_checkpoint, train_once
from kiroshi.utils.seed import seed_everything


def _to_batch(items: list[dict]) -> ImageBatch:
    images: Any = torch.stack([item["image"] for item in items])
    return ImageBatch(image=images)


class AnomalibPatchCore:
    def __init__(
        self,
        backbone: str = "wide_resnet50_2",
        pretrained: bool = True,
        coreset_ratio: float = 0.1,
        n_neighbors: int = 9,
        seed: int = 0,
        device: str = "cpu",
    ) -> None:
        seed_everything(seed)
        self.settings = {
            "backbone": backbone,
            "pretrained": pretrained,
            "coreset_ratio": coreset_ratio,
            "n_neighbors": n_neighbors,
            "seed": seed,
        }
        self.device = device
        # Our images are already prepared, and our own metrics need the raw scores.
        self.module: Any = Patchcore(
            backbone=backbone,
            pre_trained=pretrained,
            coreset_sampling_ratio=coreset_ratio,
            num_neighbors=n_neighbors,
            pre_processor=False,
            post_processor=False,
            evaluator=False,
            visualizer=False,
        )

    def fit(self, train_loader: DataLoader, val_loader: DataLoader | None = None) -> None:
        loader = DataLoader(
            train_loader.dataset,
            batch_size=train_loader.batch_size,
            num_workers=train_loader.num_workers,
            collate_fn=_to_batch,
        )
        trainer = Trainer(
            **self.module.trainer_arguments,
            accelerator="gpu" if self.device == "cuda" else "cpu",
            logger=False,
            enable_checkpointing=False,
            enable_model_summary=False,
        )
        trainer.fit(self.module, loader)
        self.module.model.to(self.device).eval()

    @torch.no_grad()
    def predict(self, images: Tensor) -> tuple[Tensor, Tensor]:
        output = self.module.model(images.to(self.device))
        return output.pred_score.reshape(len(images)), output.anomaly_map[:, 0]

    def save(self, path: Path) -> None:
        bank = self.module.model.memory_bank.cpu()
        torch.save({"settings": self.settings, "bank": bank}, path)

    @classmethod
    def load(cls, path: Path, device: str = "cpu") -> "AnomalibPatchCore":
        checkpoint = torch.load(path, weights_only=True)
        model = cls(**checkpoint["settings"], device=device)
        model.module.model.memory_bank = checkpoint["bank"]
        model.module.model.to(device).eval()
        return model


def train_anomalib(cfg: DictConfig) -> Path:
    params = {str(name): value for name, value in cfg.model.params.items()}
    return train_once(
        cfg,
        cfg.model.name,
        params,
        lambda: AnomalibPatchCore(**params, seed=cfg.seed, device=default_device()),
    )


def load_anomalib(cfg: DictConfig) -> AnomalibPatchCore:
    return AnomalibPatchCore.load(required_checkpoint(cfg), device=default_device())
