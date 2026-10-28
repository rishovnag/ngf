"""Family-tax diagnostics: the prescription, priced before training.

The v1 representation-floor diagnostic compresses a reference
forecaster's output through the model's observation map Pi_k and reads
the QLIKE cost of family membership off the difference. This module
generalizes it to *candidate* v2 families, so that the enrichment can
be priced by forward passes alone, before any v2 model is trained:

    tax(family) = mean QLIKE(map_family(H_ref)) - mean QLIKE(H_ref)

over the test region, with a DM test of mapped vs unmapped.

Maps provided:
  identity            — the full-cone family (tax = 0 by construction;
                        this is the FC estimator's family)
  pi_k                — the v1 family (reproduces v1 Table `floor`)
  pi_k + band(b)      — factored part plus the reference's own masked
                        off-diagonal residual, Gershgorin-damped
  pi_k + sector-block — same with the sector-block mask

The measured tax curve over bandwidth b is the paper's design input:
it says how much of the +0.85 the band recovers at each b, for the
cost of |mask| extra state dimensions — before training anything.
"""
from __future__ import annotations

import numpy as np
import torch

from ngf.evaluation import dm_test, qlike_series
from ngf.state import decompose, reconstruct

from .banded import gershgorin_tau

DTYPE = torch.float64


def pi_k_map(H: torch.Tensor, k: int) -> torch.Tensor:
    """The v1 observation family: reconstruct(decompose(H, k))."""
    return reconstruct(decompose(H, k))


def pi_k_band_map(H: torch.Tensor, k: int, mask: torch.Tensor,
                  rho: float = 0.95) -> torch.Tensor:
    """Enriched family: factored part + masked off-diagonal residual of
    H itself, damped to guarantee PD (greedy within-family map, like
    Pi_k itself — not the family-optimal projection; the v1 paper's
    caveat applies unchanged)."""
    s = decompose(H, k)
    P = reconstruct(s)
    E = (H - P) * mask
    lb = torch.exp(s.d).amin(dim=-1)
    tau = gershgorin_tau(lb, E, rho)
    return P + tau[..., None, None] * E


def family_tax(ref_forecasts: np.ndarray, targets: np.ndarray,
               idx: np.ndarray, map_fn, h: int = 1,
               batch: int = 256) -> dict:
    """Price a family on a reference forecaster's own forecasts.

    ref_forecasts: (T, N, N) with NaN where no forecast exists;
    targets: (T, N, N); idx: target indices (test region);
    map_fn: tensor (B, N, N) -> (B, N, N) within-family map.

    Returns mean losses, the tax, and the DM test (mapped vs unmapped;
    positive DM stat favors the unmapped reference).
    """
    T = ref_forecasts.shape[0]
    mapped = np.full_like(ref_forecasts, np.nan)
    valid = [t for t in idx if not np.any(np.isnan(ref_forecasts[t]))]
    for i in range(0, len(valid), batch):
        ts = valid[i: i + batch]
        Hb = torch.as_tensor(ref_forecasts[ts], dtype=DTYPE)
        mapped[ts] = map_fn(Hb).numpy()
    loss_ref = qlike_series(ref_forecasts, targets, idx)
    loss_map = qlike_series(mapped, targets, idx)
    stat, p, diff = dm_test(loss_map, loss_ref, h=h)
    return {
        "mean_qlike_ref": float(np.nanmean(loss_ref)),
        "mean_qlike_mapped": float(np.nanmean(loss_map)),
        "tax": float(np.nanmean(loss_map) - np.nanmean(loss_ref)),
        "dm_stat_mapped_vs_ref": stat,
        "dm_p": p,
        "loss_mapped": loss_map,
        "loss_ref": loss_ref,
    }
