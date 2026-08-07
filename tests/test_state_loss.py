"""State map and QLIKE tests: PD by construction, Pi recovery, loss
properties (nonnegative, zero iff forecast equals proxy)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from ngf.evaluation import qlike_np
from ngf.geometry import grassmann_dist, qr_retract
from ngf.state import State, decompose, qlike, reconstruct

torch.manual_seed(1)
N, k = 12, 3


def rand_state(batch=(), lam_scale=1.0):
    U = qr_retract(torch.randn(*batch, N, k, dtype=torch.float64))
    lam = torch.sort(torch.randn(*batch, k, dtype=torch.float64) * lam_scale,
                     descending=True).values
    d = torch.randn(*batch, N, dtype=torch.float64) - 2.0
    return State(U, lam, d)


def test_reconstruct_pd():
    for scale in (1.0, 5.0, 10.0):
        s = rand_state((16,), lam_scale=scale)
        w = torch.linalg.eigvalsh(reconstruct(s))
        assert w.min() > 0


def test_pi_recovers_planted_state():
    s = rand_state()
    s = State(s.U, torch.tensor([2.0, 1.0, 0.0], dtype=torch.float64),
              torch.full((N,), -4.0, dtype=torch.float64))
    Sigma = reconstruct(s)
    rec = decompose(Sigma, k)
    assert grassmann_dist(rec.U, s.U) < 1e-4
    # top eigenvalues of Sigma are close to e^lam + small idiosyncratic
    assert (rec.lam.exp() - s.lam.exp()).abs().max() < 0.1


def test_qlike_nonnegative_zero_iff_equal():
    s = rand_state((8,))
    Sigma = reconstruct(s)
    q_self = qlike(Sigma, Sigma)
    assert q_self.abs().max() < 1e-8
    H = Sigma + 0.1 * torch.eye(N, dtype=torch.float64)
    q = qlike(H, Sigma)
    assert (q > 0).all()


def test_qlike_matches_numpy():
    s1, s2 = rand_state(), rand_state()
    H, S = reconstruct(s1), reconstruct(s2)
    q_t = qlike(H.unsqueeze(0), S.unsqueeze(0)).item()
    q_n = qlike_np(H.numpy(), S.numpy())
    assert abs(q_t - q_n) < 1e-8


def test_qlike_scale_sensitivity_asymmetric():
    """QLIKE penalizes under-prediction more than over-prediction —
    the standard property that makes it the right loss for risk."""
    s = rand_state()
    Sigma = reconstruct(s)
    q_under = qlike(0.5 * Sigma, Sigma).item()
    q_over = qlike(2.0 * Sigma, Sigma).item()
    assert q_under > q_over
