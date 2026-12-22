import torch
import torchvision.transforms.v2.functional as F
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MASK_THRESHOLD = 0.5


def image_to_tensor(
    image: Image.Image,
    image_size: int,
    crop_size: int | None,
    normalize: bool = True,
) -> torch.Tensor:
    tensor = F.to_dtype(F.pil_to_tensor(image.convert("RGB")), torch.float32, scale=True)
    tensor = F.resize(tensor, [image_size, image_size], antialias=True)
    if crop_size is not None:
        tensor = F.center_crop(tensor, [crop_size, crop_size])
    if normalize:
        tensor = F.normalize(tensor, mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD))
    return tensor


def mask_to_tensor(mask: Image.Image, image_size: int, crop_size: int | None) -> torch.Tensor:
    tensor = F.to_dtype(F.pil_to_tensor(mask.convert("L")), torch.float32, scale=True)
    tensor = F.resize(
        tensor, [image_size, image_size], interpolation=F.InterpolationMode.NEAREST_EXACT
    )
    if crop_size is not None:
        tensor = F.center_crop(tensor, [crop_size, crop_size])
    return (tensor >= MASK_THRESHOLD).float()


def empty_mask(image_size: int, crop_size: int | None) -> torch.Tensor:
    side = crop_size if crop_size is not None else image_size
    return torch.zeros(1, side, side)
