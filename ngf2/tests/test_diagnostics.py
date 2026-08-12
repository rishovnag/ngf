"""Family-tax diagnostics: identity is free, Pi_k costs, bands recover."""
import numpy as np
import torch

from ngf.baselines import ewma_forecast

from ngf2.banded import band_mask
from ngf2.diagnostics import family_tax, pi_k_band_map, pi_k_map

DTYPE = torch.float64


def _ewma_and_idx(spd_series):
    Sig = spd_series.numpy()
    T = Sig.shape[0]
    ew = ewma_forecast(Sig, 0.94, (1,))
    return ew[1], Sig, np.arange(T // 2, T)


def test_identity_tax_is_zero(spd_series):
    ref, Sig, idx = _ewma_and_idx(spd_series)
    r = family_tax(ref, Sig, idx, lambda H: H)
    assert abs(r["tax"]) < 1e-12


def test_pi_k_tax_positive_on_banded_truth(spd_series):
    ref, Sig, idx = _ewma_and_idx(spd_series)
    r = family_tax(ref, Sig, idx, lambda H: pi_k_map(H, 2))
    assert r["tax"] > 0


def test_band_recovers_tax(spd_series):
    ref, Sig, idx = _ewma_and_idx(spd_series)
    m = band_mask(spd_series.shape[-1], 2)
    r_pik = family_tax(ref, Sig, idx, lambda H: pi_k_map(H, 2))
    r_band = family_tax(ref, Sig, idx,
                        lambda H: pi_k_band_map(H, 2, m))
    assert r_band["tax"] < r_pik["tax"]


def test_mapped_forecasts_stay_pd(spd_series):
    ref, Sig, idx = _ewma_and_idx(spd_series)
    m = band_mask(spd_series.shape[-1], 3)
    Hb = torch.as_tensor(ref[list(idx)], dtype=DTYPE)
    mapped = pi_k_band_map(Hb, 2, m)
    ev = torch.linalg.eigvalsh(mapped)[..., 0]
    assert (ev > 0).all()
