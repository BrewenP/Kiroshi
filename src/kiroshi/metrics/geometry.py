import numpy as np
import torch
import torchvision.transforms.v2.functional as F

from kiroshi.data.transforms import MASK_THRESHOLD

EVAL_SIZE = 256
EVAL_CROP = 224


def to_eval_geometry(
    maps: np.ndarray, masks: np.ndarray, crop: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    if maps.ndim != 3 or masks.ndim != 3:
        raise ValueError(f"Expected [N, H, W] arrays, got {maps.shape} and {masks.shape}")
    if len(maps) != len(masks):
        raise ValueError(f"Got {len(maps)} maps for {len(masks)} masks")
    aligned_maps = _align(maps, F.InterpolationMode.BILINEAR, crop)
    aligned_masks = _align(masks, F.InterpolationMode.NEAREST_EXACT, crop)
    return aligned_maps, aligned_masks >= MASK_THRESHOLD


def _align(arrays: np.ndarray, interpolation: F.InterpolationMode, crop: bool) -> np.ndarray:
    tensor = torch.from_numpy(arrays.astype(np.float32))
    if arrays.shape[1:] == (EVAL_CROP, EVAL_CROP):
        if not crop:
            raise ValueError(
                f"{EVAL_CROP}x{EVAL_CROP} arrays are already cropped: the border is lost, "
                "so they cannot be evaluated with crop=False"
            )
        return tensor.numpy()
    tensor = F.resize(tensor, [EVAL_SIZE, EVAL_SIZE], interpolation=interpolation, antialias=True)
    if crop:
        tensor = F.center_crop(tensor, [EVAL_CROP, EVAL_CROP])
    return tensor.numpy()
