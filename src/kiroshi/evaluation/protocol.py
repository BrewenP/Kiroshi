from typing import Protocol

from torch import Tensor
from torch.utils.data import DataLoader


class AnomalyModel(Protocol):
    """Higher scores mean more anomalous."""

    def fit(self, train_loader: DataLoader, val_loader: DataLoader | None = None) -> None: ...

    def predict(self, images: Tensor) -> tuple[Tensor, Tensor]:
        """Return scores [B] and maps [B, H, W] for images [B, 3, H, W]."""
        ...
