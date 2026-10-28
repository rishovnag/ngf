#!/usr/bin/env python3
"""Synthetic gate for the v2 estimators (real-data training is gated on
this passing, mirroring the v1 discipline).

Planted generator: Sigma*_t = U*_t Lam U*_t^T + D + B, with U*_t rotating
at constant geodesic velocity in Gr(N, k) (as in v1 Fig. 3), D a fixed
idiosyncratic diagonal, and B a fixed *banded* off-diagonal residual —
i.e. the truth genuinely lives outside the rank-k+diagonal family.
Observations carry Wishart noise (nu = 40).

Checks (asserted):
  1. Family tax is real and orderable on the reference smoother:
     tax(Pi_k) > tax(Pi_k + band) > tax(identity) = 0.
  2. Nesting: the untrained FC filter with beta = 1, linear anchor,
     gamma frozen at 1 - lambda reproduces the EWMA baseline forecasts
     to machine precision.
  3. The banded corrector's oracle correction (current masked residual)
     strictly improves one-step QLIKE of the factored oracle state.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from ngf.baselines import ewma_forecast
from ngf.geometry import grassmann_exp
from ngf.state import decompose, qlike, reconstruct

from ngf2.banded import band_mask, gershgorin_tau, masked_residual
from ngf2.config import load_config
from ngf2.diagnostics import family_tax, pi_k_band_map, pi_k_map
from ngf2.fusion import ConeFusionFilter, filter_series_fused

DTYPE = torch.float64


def planted_series(T=400, N=8, k=2, seed=0, nu=40, band_b=2,
                   band_scale=0.15):
    g = torch.Generator().manual_seed(seed)
    U = torch.linalg.qr(torch.randn(N, k, generator=g,
                                    dtype=DTYPE))[0]
    Delta = torch.randn(N, k, generator=g, dtype=DTYPE)
    Delta = 0.01 * (Delta - U @ (U.T @ Delta))
    lam = torch.tensor([2.0, 1.0][:k], dtype=DTYPE).exp()
    D = 0.1 * torch.ones(N, dtype=DTYPE)
    mask = band_mask(N, band_b)
    Bfix = torch.randn(N, N, generator=g, dtype=DTYPE) * band_scale
    Bfix = 0.5 * (Bfix + Bfix.T) * mask
    # damp B so the truth is PD: |B| rows < min D
    tau = gershgorin_tau(D.amin(), Bfix, 0.8)
    Bfix = tau * Bfix
    Sig_true, Sig_obs = [], []
    for t in range(T):
        S = (U * lam) @ U.T + torch.diag(D) + Bfix
        Sig_true.append(S)
        L = torch.linalg.cholesky(S / nu)
        X = L @ torch.randn(N, nu, generator=g, dtype=DTYPE)
        Sig_obs.append(X @ X.T)
        U = grassmann_exp(U, Delta)
        Delta = Delta - U @ (U.T @ Delta)
    return torch.stack(Sig_true), torch.stack(Sig_obs)


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    N, k, T = 8, 2, 400
    Sig_true, Sig_obs = planted_series(T=T, N=N, k=k)
    Sig = Sig_obs.numpy()
    test_idx = np.arange(T // 2, T)
    lam_ewma = 0.94

    # ── 1. Family-tax ordering on the reference smoother ─────────────────
    ew = ewma_forecast(Sig, lam_ewma, (1,))
    mask = band_mask(N, 2)
    tax_pik = family_tax(ew[1], Sig, test_idx,
                         lambda H: pi_k_map(H, k))["tax"]
    tax_band = family_tax(ew[1], Sig, test_idx,
                          lambda H: pi_k_band_map(H, k, mask))["tax"]
    tax_id = family_tax(ew[1], Sig, test_idx, lambda H: H)["tax"]
    print(f"tax(Pi_k) = {tax_pik:+.4f}  tax(Pi_k+band) = {tax_band:+.4f}  "
          f"tax(id) = {tax_id:+.4f}")
    assert tax_pik > 0, "compression tax should be positive on planted data"
    assert tax_band < tax_pik, "band should recover part of the tax"
    assert abs(tax_id) < 1e-12, "identity map must be free"

    # ── 2. Nesting: beta = 1, linear anchor, gamma = 1 - lambda == EWMA ──
    cfg = load_config(k=k, n_exog=0, fixed_beta=1.0,
                      anchor_gamma_init=1.0 - lam_ewma,
                      anchor_gamma_learnable=False,
                      anchor_space="linear", fuse_space="linear",
                      variant="fc", band_enabled=False)
    model = ConeFusionFilter(N, k, cfg).to(DTYPE)
    exog = torch.zeros(T, 0, dtype=DTYPE)
    res = filter_series_fused(model, Sig_obs, exog, cfg, horizons=(1,))
    fused = res["one_step"].numpy()             # forecast of blocks 2..T-1
    max_err = 0.0
    for i in range(fused.shape[0]):
        t = i + 2
        max_err = max(max_err,
                      float(np.abs(fused[i] - ew[1][t]).max()
                            / (np.abs(ew[1][t]).max() + 1e-300)))
    print(f"nesting max rel err vs EWMA = {max_err:.2e}")
    assert max_err < 1e-10, "beta=1 linear fusion must reproduce EWMA"

    # ── 3. Oracle banded correction improves the factored oracle ─────────
    s = decompose(Sig_obs, k)
    P = reconstruct(s)
    E = masked_residual(Sig_obs, s, mask)
    lb = torch.exp(s.d).amin(dim=-1)
    tau = gershgorin_tau(lb, E, 0.9)
    Pc = P + tau[:, None, None] * E
    q_plain = qlike(P, Sig_obs).mean().item()
    q_corr = qlike(Pc, Sig_obs).mean().item()
    print(f"oracle QLIKE factored = {q_plain:.4f}  +band = {q_corr:.4f}")
    assert q_corr < q_plain, "oracle banded correction must improve QLIKE"
    ev = torch.linalg.eigvalsh(Pc)[..., 0].min().item()
    assert ev > 0, "corrected matrices must stay PD"

    print("\nAll v2 synthetic checks passed.")


if __name__ == "__main__":
    main()
