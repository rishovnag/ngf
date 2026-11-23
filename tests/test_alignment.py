"""Horizon alignment: the h-step forecast of block t may depend on
observations up to block t - h and on nothing later.

Every forecaster shares the convention "entry t of the horizon-h array is
the forecast of block t issued at t - h". The test perturbs one
observation in the test region (so that no fitted parameter changes) and
checks that the first h-step forecast to move is the one for block
s + h. A forecast that moves earlier is conditioned on information
inside its own horizon (the stores written before November 2026 had this
defect in the filter's iterated forecasts: "h = 5" used block t - 4).
"""
import numpy as np
import pytest
import torch

from ngf.baselines import (diurnal_ewma_forecast, ewma_forecast,
                           geodesic_rw_forecast, har_drd_forecast,
                           ledoit_wolf_forecast, spdsru_forecast,
                           vech_gru_forecast)
from ngf.config import load_config
from ngf.model import NGF
from ngf.train import ngf_forecasts

T, N, K = 150, 6, 2
FIT, VAL, S = 80, 105, 125          # perturb block S, inside the test region
HZ = (1, 5)


def _store(seed=0):
    rng = np.random.RandomState(seed)
    Sig = []
    for t in range(T):
        W = rng.randn(N, 24) * (1.0 + 0.5 * np.sin(2 * np.pi * (t % 5) / 5))
        Sig.append(1e-4 * (np.eye(N) + W @ W.T / 24))
    phase = 2 * np.pi * (np.arange(T) % 5) / 5
    exog = np.column_stack([rng.randn(T), rng.randn(T),
                            np.sin(phase), np.cos(phase)])
    return {"rcov": np.stack(Sig), "exog": exog,
            "block_id": np.arange(T) % 5}


def _perturbed(store):
    out = dict(store)
    Sig = store["rcov"].copy()
    Sig[S] = 3.0 * Sig[S]
    out["rcov"] = Sig
    return out


def _first_change(a, b):
    for t in range(T):
        if np.isfinite(a[t]).all() and not np.allclose(a[t], b[t],
                                                       rtol=1e-9, atol=0.0):
            return t
    return None


def _cfg(**kw):
    base = dict(k=K, gru_hidden=12, gain_hidden=6, seq_len=12, batch_size=4,
                epochs=2, warmup_epochs=1, early_stopping_patience=2,
                horizons=list(HZ), spdsru_channels=2, spdsru_scales=2)
    base.update(kw)
    return load_config(**base)


def _check(fc0, fc1, name):
    for h in HZ:
        first = _first_change(fc0[h], fc1[h])
        assert first is not None, f"{name}: h={h} forecast ignores the data"
        assert first >= S + h, (f"{name}: the h={h} forecast of block {first} "
                                f"depends on block {S} (horizon {first - S})")
        assert first == S + h, f"{name}: h={h} first change at {first}"


@pytest.mark.parametrize("name,fn", [
    ("EWMA", lambda Sg: ewma_forecast(Sg, 0.94, HZ)),
    ("Cholesky-HAR", lambda Sg: har_drd_forecast(Sg, VAL, (1, 5), HZ)),
    ("Ledoit-Wolf", lambda Sg: ledoit_wolf_forecast(Sg, 20, HZ)),
    ("Geodesic RW", lambda Sg: geodesic_rw_forecast(Sg, K, horizons=HZ)),
])
def test_closed_form_benchmarks(name, fn):
    st = _store()
    _check(fn(st["rcov"]), fn(_perturbed(st)["rcov"]), name)


def test_diurnal_ewma():
    """The phase factors come from the training region and the forgetting
    factor from the validation region, so a test-region perturbation
    changes neither; the forecast of block t uses the factor of block t."""
    run = lambda s: diurnal_ewma_forecast(s["rcov"], s["block_id"],
                                          FIT, VAL, HZ)
    st = _store()
    (a, ia), (b, ib) = run(st), run(_perturbed(st))
    assert ia["lambda"] == ib["lambda"]
    assert np.array_equal(ia["phase_factors"], ib["phase_factors"])
    _check(a, b, "diurnal EWMA")
    # with constant phase factors it is EWMA at the selected rate
    flat = dict(st, block_id=np.zeros(T, dtype=int))
    fc, info = diurnal_ewma_forecast(flat["rcov"], flat["block_id"],
                                     FIT, VAL, HZ, n_phase=1)
    for h in HZ:
        ref = ewma_forecast(st["rcov"], info["lambda"][h], (h,))[h]
        assert np.allclose(fc[h][h:], ref[h:], rtol=1e-12, atol=0.0)


def test_vech_gru():
    st, cfg = _store(), _cfg()
    run = lambda s: vech_gru_forecast(s["rcov"], FIT, VAL, cfg, K,
                                      seed=0, horizons=HZ, exog=s["exog"])
    _check(run(st), run(_perturbed(st)), "vech-GRU")


def test_spdsru():
    st, cfg = _store(), _cfg()
    run = lambda s: spdsru_forecast(s["rcov"], FIT, VAL, cfg, seed=0,
                                    horizons=HZ)[0]
    _check(run(st), run(_perturbed(st)), "SPD-SRU")


def _random_filter(cfg):
    torch.manual_seed(0)
    m = NGF(N, K, cfg).double()
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.05)
    return m


def test_filter_iterated_forecasts():
    st, cfg = _store(), _cfg()
    m = _random_filter(cfg)
    _check(ngf_forecasts(m, st, cfg),
           ngf_forecasts(m, _perturbed(st), cfg), "NGF")


def test_filter_iterate_matches_training_convention():
    """The h-step forecast stored at t + h equals h predict steps from the
    filtered state at t, which is what sequence_loss trains."""
    st, cfg = _store(), _cfg()
    m = _random_filter(cfg)
    fc = ngf_forecasts(m, st, cfg)
    from ngf.state import decompose, reconstruct
    from ngf.train import prepare
    Sig, exog = prepare(st, cfg)
    L = 40                                   # window ending at block L - 1
    obs = [decompose(Sig[t: t + 1], K, cfg["eig_floor"], cfg["resid_floor"])
           for t in range(L)]
    with torch.no_grad():
        out = m(obs, exog[:L].unsqueeze(0), horizons=list(HZ))
    for h in HZ:
        want = reconstruct(out["iterated"][h])[0].numpy()
        assert np.allclose(fc[h][L - 1 + h], want, rtol=1e-8, atol=0.0), h
