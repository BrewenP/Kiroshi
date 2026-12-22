import torch
from torch import Tensor
from torch.utils.data import DataLoader


class RandomModel:
    def __init__(self, seed: int = 0) -> None:
        self.generator = torch.Generator().manual_seed(seed)

    def fit(self, train_loader: DataLoader, val_loader: DataLoader | None = None) -> None:
        pass

    def predict(self, images: Tensor) -> tuple[Tensor, Tensor]:
        maps = torch.rand(len(images), *images.shape[-2:], generator=self.generator)
        return maps.amax(dim=(1, 2)), maps
