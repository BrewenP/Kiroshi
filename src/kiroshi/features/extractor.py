import timm
import torch
import torch.nn.functional as F
from torch import Tensor

LAYERS = (2, 3)


class FeatureExtractor:
    def __init__(
        self,
        backbone: str = "wide_resnet50_2.racm_in1k",
        pretrained: bool = True,
        device: str = "cpu",
    ) -> None:
        self.model = timm.create_model(
            backbone, pretrained=pretrained, features_only=True, out_indices=LAYERS
        )
        self.model.eval().to(device)
        self.device = device

    @torch.no_grad()
    def __call__(self, images: Tensor) -> Tensor:
        outputs = self.model(images.to(self.device))
        layers = [F.avg_pool2d(x, kernel_size=3, stride=1, padding=1) for x in outputs]
        grid = layers[0].shape[-2:]
        resized = [F.interpolate(x, size=grid, mode="bilinear") for x in layers[1:]]
        return torch.cat([layers[0], *resized], dim=1)


def to_patches(features: Tensor) -> Tensor:
    return features.permute(0, 2, 3, 1).reshape(-1, features.shape[1])
