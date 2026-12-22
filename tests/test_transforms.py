import numpy as np
import torch
from PIL import Image

from kiroshi.data.transforms import IMAGENET_MEAN, empty_mask, image_to_tensor, mask_to_tensor


def test_image_normalization() -> None:
    image = Image.new("RGB", (64, 64), color=(124, 116, 104))
    tensor = image_to_tensor(image, 256, 224)
    assert tensor.shape == (3, 224, 224)
    assert tensor.abs().max() < 0.02
    raw = image_to_tensor(image, 32, None, normalize=False)
    assert torch.allclose(raw[:, 0, 0], torch.tensor(IMAGENET_MEAN), atol=0.01)


def test_mask_is_binary_after_resize() -> None:
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[:, 32:] = 255
    tensor = mask_to_tensor(Image.fromarray(mask), 256, 224)
    assert tensor.shape == (1, 224, 224)
    assert set(tensor.unique().tolist()) == {0.0, 1.0}
    assert tensor[0, :, -1].all()


def test_empty_mask() -> None:
    assert empty_mask(256, 224).shape == (1, 224, 224)
    assert empty_mask(256, None).shape == (1, 256, 256)


def test_resized_mask_is_not_shifted() -> None:
    mask = np.zeros((700, 700), dtype=np.uint8)
    mask[290:410, 290:410] = 255
    tensor = mask_to_tensor(Image.fromarray(mask), 256, None)[0]
    assert torch.equal(tensor, tensor.flip(0))
    assert torch.equal(tensor, tensor.flip(1))
