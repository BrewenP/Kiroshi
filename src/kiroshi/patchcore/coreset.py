import torch
from torch import Tensor


def greedy_coreset(
    features: Tensor, ratio: float = 0.1, proj_dim: int = 128, seed: int = 0
) -> Tensor:
    if not 0 < ratio <= 1:
        raise ValueError(f"ratio must be in (0, 1], got {ratio}")
    n_vectors, n_dims = features.shape
    n_kept = max(1, int(n_vectors * ratio))

    generator = torch.Generator().manual_seed(seed)
    projected = features @ torch.randn(n_dims, proj_dim, generator=generator)

    last = int(torch.randint(n_vectors, (1,), generator=generator))
    selected = [last]
    distances = torch.full((n_vectors,), float("inf"))
    while len(selected) < n_kept:
        to_last = torch.norm(projected - projected[last], dim=1)
        distances = torch.minimum(distances, to_last)
        distances[last] = -float("inf")
        last = int(distances.argmax())
        selected.append(last)
    return torch.tensor(selected)
