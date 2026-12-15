import random

import numpy as np
import torch

from kiroshi.utils.seed import seed_everything


def draw() -> tuple[float, float, float]:
    return random.random(), float(np.random.rand())  # noqa: NPY002, float(torch.rand(1))


def test_seed_everything_repeats() -> None:
    seed_everything(3)
    first = draw()
    seed_everything(3, deterministic=True)
    assert draw() == first
    assert torch.backends.cudnn.deterministic
    seed_everything(4)
    assert draw() != first
    assert not torch.backends.cudnn.deterministic
