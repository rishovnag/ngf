"""The forecast store and the batched scoring used by
scripts/combination_analysis.py agree with the reference implementations
in ngf.evaluation, on which every stored loss series is based."""
import importlib.util
import sys
from pathlib import Path

import numpy as np

from ngf.evaluation import mcs, qlike_series
from ngf.forecast_store import list_forecasts, load_forecasts, save_forecasts

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "combination_analysis", ROOT / "scripts" / "combination_analysis.py")
ca = importlib.util.module_from_spec(spec)
sys.modules["combination_analysis"] = ca
spec.loader.exec_module(ca)

T, N = 60, 5


def _spd(rng, n, scale=1e-4):
    W = rng.randn(n, N, 3 * N)
    return scale * (np.eye(N) + W @ W.transpose(0, 2, 1) / (3 * N))


def test_forecast_store_round_trip_is_exact(tmp_path):
    rng = np.random.RandomState(0)
    fcs = []
    for _ in range(3):
        fc = {h: _spd(rng, T) for h in (1, 5)}
        fc[5][:5] = np.nan
        fcs.append(fc)
    idx = np.arange(20, T)
    save_forecasts(tmp_path, "Geodesic RW/drift", fcs, idx, seeds=[0, 1, 2])
    save_forecasts(tmp_path, "EWMA", [{h: fcs[0][h][idx] for h in (1, 5)}],
                   idx, sliced=True)
    files = list_forecasts(tmp_path)
    assert set(files) == {"Geodesic RW/drift", "EWMA"}
    f = load_forecasts(files["Geodesic RW/drift"])
    assert f["horizons"] == [1, 5] and list(f["seeds"]) == [0, 1, 2]
    assert np.array_equal(f["idx"], idx)
    for h in (1, 5):
        assert f[h].shape == (3, len(idx), N, N)
        for s in range(3):
            assert np.array_equal(f[h][s], fcs[s][h][idx])      # bit-exact
    e = load_forecasts(files["EWMA"])
    assert np.array_equal(e[1][0], fcs[0][1][idx])


def gmv_backtest(forecasts: np.ndarray, targets: np.ndarray,
                 idx: np.ndarray, blocks_per_year: float) -> dict:
    """Reference implementation, one block at a time: weights
    w = H^{-1} 1 / (1' H^{-1} 1) from each forecast, portfolio variance
    from the realized covariance of the same block, mean turnover."""
    N = targets.shape[-1]
    ones = np.ones(N)
    w_prev, tos, vars_ = None, [], []
    for t in idx:
        H = forecasts[t]
        if np.any(np.isnan(H)):
            continue
        x = np.linalg.solve(H, ones)
        w = x / (ones @ x)
        vars_.append(w @ targets[t] @ w)
        if w_prev is not None:
            tos.append(np.abs(w - w_prev).sum())
        w_prev = w
    return {
        "realized_var_ann": float(np.mean(vars_) * blocks_per_year),
        "mean_turnover": float(np.mean(tos)) if tos else np.nan,
        "n_blocks": len(vars_),
    }


def test_batched_scores_match_the_reference_implementations():
    rng = np.random.RandomState(1)
    S, H = _spd(rng, T), _spd(rng, 2 * T).reshape(2, T, N, N)
    idx = np.arange(T)
    q = ca.qlike_batch(H, S)
    var, to = ca.gmv_batch(H, S)
    for s in range(2):
        assert np.allclose(q[s], qlike_series(H[s], S, idx), rtol=1e-11,
                           atol=1e-11)
        ref = gmv_backtest(H[s], S, idx, 1250.0)
        assert np.isclose(var[s].mean() * 1250.0, ref["realized_var_ann"],
                          rtol=1e-12)
        assert np.isclose(to[s], ref["mean_turnover"], rtol=1e-12)
    assert np.allclose(ca.frobenius_batch(H, S)[1, 3],
                       np.sum((H[1, 3] - S[3]) ** 2))
    # a forecast that is not positive definite scores NaN, as qlike_np does
    bad = H.copy()
    bad[0, 4] = -bad[0, 4]
    assert np.isnan(ca.qlike_batch(bad, S)[0, 4])
    assert np.isnan(qlike_series(bad[0], S, idx)[4])


def test_rank_k_truncation_keeps_the_diagonal_and_the_top_k_space():
    rng = np.random.RandomState(2)
    H = _spd(rng, 7)
    P = ca.pi_k(H, 2)
    assert np.allclose(np.einsum("tii->ti", P), np.einsum("tii->ti", H))
    assert np.linalg.eigvalsh(P).min() > 0
    w, V = np.linalg.eigh(H)
    low = np.einsum("tik,tk,tjk->tij", V[:, :, -2:], w[:, -2:], V[:, :, -2:])
    off = ~np.eye(N, dtype=bool)
    assert np.allclose(P[:, off], low[:, off])


def test_specification_parsing():
    assert ca.parse_spec("NGF-FC=ngf2/results/fc_main_v5") == (
        "NGF-FC", Path("ngf2/results/fc_main_v5"), "NGF-FC")
    assert ca.parse_spec("NGF-FC (frozen)=a/b::NGF-FC") == (
        "NGF-FC (frozen)", Path("a/b"), "NGF-FC")


def test_mcs_keeps_the_better_model_and_is_order_invariant():
    rng = np.random.RandomState(3)
    base = rng.randn(400)
    L = {"good": base ** 2, "same": base ** 2 + 1e-3 * rng.randn(400),
         "bad": base ** 2 + 0.6 + 0.3 * rng.randn(400)}
    surv, p = mcs(L, 0.10, 300, 10)
    assert "bad" not in surv and "good" in surv and p["bad"] < 0.10
    surv2, p2 = mcs({k: L[k] for k in ("bad", "same", "good")}, 0.10, 300, 10)
    assert set(surv2) == set(surv) and np.isclose(p2["bad"], p["bad"])
