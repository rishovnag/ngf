import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
import torch

DTYPE = torch.float64


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
    np.random.seed(0)


@pytest.fixture
def spd_series():
    """A short SPD-valued series (T, N, N): two factors, a diagonal, and a
    banded residual outside the rank-k-plus-diagonal class."""
    T, N, k = 60, 8, 2
    g = torch.Generator().manual_seed(1)
    U = torch.linalg.qr(torch.randn(N, k, generator=g, dtype=DTYPE))[0]
    lam = torch.tensor([2.0, 0.7], dtype=DTYPE).exp()
    D = 0.1 * torch.ones(N, dtype=DTYPE)
    B = torch.randn(N, N, generator=g, dtype=DTYPE) * 0.05
    B = 0.5 * (B + B.T)
    B = B - torch.diag(torch.diagonal(B))
    idx = torch.arange(N)
    B = B * ((idx[:, None] - idx[None, :]).abs() <= 2).to(DTYPE)
    out = []
    for t in range(T):
        noise = torch.randn(N, N, generator=g, dtype=DTYPE) * 0.02
        noise = noise @ noise.T
        out.append((U * lam) @ U.T + torch.diag(D) + 0.5 * B + noise)
    return torch.stack(out)
