"""Geometry unit tests (paper Appendix A):
Exp o Log = id (Grassmann, SPD both metrics), horizontality of the Log,
gauge invariance of Grassmann statistics, affine invariance of d_AI.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from ngf.geometry import (grassmann_dist, grassmann_exp, grassmann_log,
                          horizontal_project, principal_angles,
                          procrustes_align, qr_retract, spd_dist_ai,
                          spd_dist_le, spd_expm, spd_geodesic, spd_logm)

torch.manual_seed(0)
N, k = 10, 3


def rand_point(batch=()):
    return qr_retract(torch.randn(*batch, N, k, dtype=torch.float64))


def rand_spd(n=6):
    A = torch.randn(n, n, dtype=torch.float64)
    return A @ A.T + n * torch.eye(n, dtype=torch.float64)


def test_exp_log_identity():
    U1, U2 = rand_point((8,)), rand_point((8,))
    Delta = grassmann_log(U1, U2)
    U2_rec = grassmann_exp(U1, Delta)
    # subspace equality, not matrix equality (gauge freedom)
    assert grassmann_dist(U2_rec, U2).max() < 1e-6  # clamp floor ~sqrt(2 eps)


def test_log_is_horizontal():
    U1, U2 = rand_point(), rand_point()
    Delta = grassmann_log(U1, U2)
    assert (U1.T @ Delta).abs().max() < 1e-10


def test_exp_of_log_norm_is_distance():
    U1, U2 = rand_point(), rand_point()
    Delta = grassmann_log(U1, U2)
    th = principal_angles(U1, U2)
    assert torch.allclose(torch.linalg.svdvals(Delta),
                          th.sort(descending=True).values, atol=1e-8)


def test_gauge_invariance():
    U1, U2 = rand_point(), rand_point()
    R1, _ = torch.linalg.qr(torch.randn(k, k, dtype=torch.float64))
    R2, _ = torch.linalg.qr(torch.randn(k, k, dtype=torch.float64))
    d1 = grassmann_dist(U1, U2)
    d2 = grassmann_dist(U1 @ R1, U2 @ R2)
    assert torch.allclose(d1, d2, atol=1e-10)


def test_procrustes_preserves_span():
    U1, U2 = rand_point(), rand_point()
    U2a = procrustes_align(U2, U1)
    assert grassmann_dist(U2a, U2) < 1e-6           # same subspace (clamp floor)
    assert ((U2a - U1) ** 2).sum() <= ((U2 - U1) ** 2).sum() + 1e-12


def test_horizontal_projection():
    U = rand_point()
    W = torch.randn(N, k, dtype=torch.float64)
    D = horizontal_project(U, W)
    assert (U.T @ D).abs().max() < 1e-12


def test_spd_exp_log_identity():
    A = rand_spd()
    assert torch.allclose(spd_expm(spd_logm(A)), A, atol=1e-9)


def test_affine_invariance_ai():
    A, B = rand_spd(), rand_spd()
    M = torch.randn(6, 6, dtype=torch.float64)
    M = M @ M.T + 6 * torch.eye(6, dtype=torch.float64)  # invertible
    d1 = spd_dist_ai(A, B)
    d2 = spd_dist_ai(M @ A @ M.T, M @ B @ M.T)
    assert torch.allclose(d1, d2, atol=1e-7)


def test_le_not_affine_invariant_but_congruence_by_rotation():
    A, B = rand_spd(), rand_spd()
    Q, _ = torch.linalg.qr(torch.randn(6, 6, dtype=torch.float64))
    d1 = spd_dist_le(A, B)
    d2 = spd_dist_le(Q @ A @ Q.T, Q @ B @ Q.T)
    assert torch.allclose(d1, d2, atol=1e-8)       # rotation invariance


def test_geodesic_det_no_swelling():
    """Fig. 1: along LE and AI geodesics between equal-determinant SPD
    matrices the determinant is constant; Euclidean interpolation bulges."""
    A = torch.diag(torch.tensor([2.0, 1.0], dtype=torch.float64))
    th = torch.tensor(np.pi / 3, dtype=torch.float64)
    R = torch.tensor([[torch.cos(th), -torch.sin(th)],
                      [torch.sin(th), torch.cos(th)]], dtype=torch.float64)
    B = R @ A @ R.T
    det0 = torch.det(A)
    for t in (0.25, 0.5, 0.75):
        for metric in ("LE", "AI"):
            dg = torch.det(spd_geodesic(A, B, t, metric))
            assert torch.allclose(dg, det0, atol=1e-8), (metric, t)
        de = torch.det((1 - t) * A + t * B)
        assert de > det0 + 1e-3                     # swelling
