import pytest
import torch

from kiroshi.patchcore.coreset import greedy_coreset


@pytest.mark.parametrize("seed", range(5))
def test_every_group_is_covered(seed: int) -> None:
    generator = torch.Generator().manual_seed(seed)
    groups = torch.tensor([0] * 90 + [1] * 8 + [2] * 2)
    centers = torch.eye(3, 16) * 100
    points = centers[groups] + torch.randn(100, 16, generator=generator)
    kept = greedy_coreset(points, ratio=0.03, seed=seed)
    assert set(groups[kept].tolist()) == {0, 1, 2}


def test_size_without_duplicates() -> None:
    kept = greedy_coreset(torch.randn(50, 16), ratio=0.5)
    assert len(kept) == len(set(kept.tolist())) == 25


def test_identical_points_are_not_picked_twice() -> None:
    kept = greedy_coreset(torch.ones(20, 16), ratio=1.0)
    assert sorted(kept.tolist()) == list(range(20))


def test_at_least_one_vector_is_kept() -> None:
    assert len(greedy_coreset(torch.randn(5, 16), ratio=0.1)) == 1


def test_seed_makes_it_reproducible() -> None:
    points = torch.randn(200, 16)
    first, second = (greedy_coreset(points, seed=3) for _ in range(2))
    assert first.tolist() == second.tolist()


@pytest.mark.parametrize("ratio", [0.0, 1.5])
def test_invalid_ratio(ratio: float) -> None:
    with pytest.raises(ValueError, match="ratio"):
        greedy_coreset(torch.randn(5, 16), ratio=ratio)
