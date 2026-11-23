"""Grassmann geometry: Exp o Log = id, horizontality of the Log, and
invariance of every statistic to the rotation of the frame."""
import numpy as np
import torch

from ngf.geometry import (grassmann_dist, grassmann_exp, grassmann_log,
                          horizontal_project, principal_angles,
                          procrustes_align, qr_retract)

torch.manual_seed(0)
N, k = 10, 3


def rand_point(batch=()):
    return qr_retract(torch.randn(*batch, N, k, dtype=torch.float64))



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
