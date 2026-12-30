import pytest
import torch

from kiroshi.features.extractor import FeatureExtractor, to_patches


@pytest.fixture(scope="module")
def extractor() -> FeatureExtractor:
    return FeatureExtractor("resnet18", pretrained=False)


def test_shape(extractor: FeatureExtractor) -> None:
    assert extractor(torch.zeros(2, 3, 64, 64)).shape == (2, 384, 8, 8)


def test_an_image_does_not_depend_on_its_batch(extractor: FeatureExtractor) -> None:
    image, other = torch.randn(2, 1, 3, 64, 64)
    alone = extractor(image)
    in_batch = extractor(torch.cat([image, other * 3 + 1]))[:1]
    torch.testing.assert_close(alone, in_batch, atol=1e-4, rtol=1e-4)


def test_patches_keep_the_channels_of_a_cell_together() -> None:
    features = torch.arange(8).reshape(1, 2, 2, 2)
    assert to_patches(features).tolist() == [[0, 4], [1, 5], [2, 6], [3, 7]]


def test_patches_follow_the_images() -> None:
    features = torch.arange(24).reshape(2, 3, 2, 2)
    torch.testing.assert_close(to_patches(features)[4:], to_patches(features[1:]))
