from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader
from torchvision.transforms.v2.functional import gaussian_blur

from kiroshi.features.extractor import FeatureExtractor, to_patches
from kiroshi.patchcore.coreset import greedy_coreset

CHUNK_SIZE = 1024


class PatchCore:
    def __init__(
        self,
        backbone: str = "wide_resnet50_2.racm_in1k",
        pretrained: bool = True,
        coreset_ratio: float = 0.1,
        n_neighbors: int = 9,
        sigma: float = 4.0,
        reweight: bool = True,
        seed: int = 0,
        device: str = "cpu",
    ) -> None:
        self.settings = {
            "backbone": backbone,
            "pretrained": pretrained,
            "coreset_ratio": coreset_ratio,
            "n_neighbors": n_neighbors,
            "sigma": sigma,
            "reweight": reweight,
            "seed": seed,
        }
        self.extractor = FeatureExtractor(backbone, pretrained, device)
        self.coreset_ratio = coreset_ratio
        self.n_neighbors = n_neighbors
        self.sigma = sigma
        self.reweight = reweight
        self.seed = seed
        self.bank = torch.empty(0)

    def fit(self, train_loader: DataLoader, val_loader: DataLoader | None = None) -> None:
        patches = torch.cat([to_patches(self.extractor(batch["image"])) for batch in train_loader])
        self.bank = patches[greedy_coreset(patches, self.coreset_ratio, seed=self.seed)]

    def predict(self, images: Tensor) -> tuple[Tensor, Tensor]:
        if len(self.bank) == 0:
            raise RuntimeError("The memory bank is empty: call fit() or load() first")
        features = self.extractor(images)
        n_images, _, height, width = features.shape
        patches = to_patches(features)
        distances, neighbors = self._nearest(patches)

        patches = patches.reshape(n_images, height * width, -1)
        distances = distances.reshape(n_images, -1)
        neighbors = neighbors.reshape(n_images, -1)

        scores = distances.amax(dim=1)
        if self.reweight:
            scores = scores * self._weights(patches, distances, neighbors)
        grid = distances.reshape(n_images, height, width)
        return scores, self._to_maps(grid, images.shape[-2:])

    def save(self, path: Path) -> None:
        torch.save({"settings": self.settings, "bank": self.bank.cpu()}, path)

    @classmethod
    def load(cls, path: Path, device: str = "cpu") -> "PatchCore":
        checkpoint = torch.load(path, weights_only=True)
        model = cls(**checkpoint["settings"], device=device)
        model.bank = checkpoint["bank"].to(device)
        return model

    def _nearest(self, patches: Tensor) -> tuple[Tensor, Tensor]:
        # Chunks keep the distance table small: 32 images at once would need 2.7 GB.
        results = [torch.cdist(chunk, self.bank).min(dim=1) for chunk in patches.split(CHUNK_SIZE)]
        distances = torch.cat([result.values for result in results])
        return distances, torch.cat([result.indices for result in results])

    def _weights(self, patches: Tensor, distances: Tensor, neighbors: Tensor) -> Tensor:
        n_neighbors = min(self.n_neighbors, len(self.bank))
        weights = []
        for image_patches, image_distances, image_neighbors in zip(
            patches, distances, neighbors, strict=True
        ):
            worst = image_distances.argmax()
            nearest = self.bank[image_neighbors[worst]]
            around = torch.cdist(nearest[None], self.bank)[0].topk(n_neighbors, largest=False)
            to_around = torch.cdist(image_patches[worst][None], self.bank[around.indices])[0]
            # softmax avoids the overflow of exp() on distances above 88.
            weights.append(1 - torch.softmax(to_around, dim=0)[0])
        return torch.stack(weights)

    def _to_maps(self, grid: Tensor, size: torch.Size) -> Tensor:
        maps = F.interpolate(grid[:, None], size=size)
        kernel_size = 2 * int(4 * self.sigma + 0.5) + 1
        return gaussian_blur(maps, [kernel_size, kernel_size], [self.sigma, self.sigma])[:, 0]
