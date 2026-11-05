"""Training engine for NGF on the RCOV store.

Chronological 60/20/20 split. Trains with truncated-BPTT sequence batches
against the single QLIKE objective (one-step filtered + iterated endpoint
horizons), validates on one-step QLIKE over the validation region,
early-stops, and evaluates by running the filter across the full series.
"""
from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import torch

from .model import NGF, filter_series, sequence_loss
from .state import State, decompose

DTYPE = torch.float64


def splits(T: int, cfg: dict):
    tr = int(T * cfg["train_split"])
    va = int(T * (cfg["train_split"] + cfg["val_split"]))
    return tr, va


def prepare(store: dict, cfg: dict, estimator: str | None = None):
    est = estimator or cfg["rcov_estimator"]
    Sig = torch.as_tensor(store[est], dtype=DTYPE)
    exog = torch.as_tensor(store["exog"], dtype=DTYPE)
    # standardize exog on the training region only
    tr, _ = splits(len(Sig), cfg)
    mu, sd = exog[:tr].mean(0), exog[:tr].std(0) + 1e-12
    exog = (exog - mu) / sd
    return Sig, exog


def _slice_state(all_state: State, idx: torch.Tensor) -> State:
    return State(all_state.U[idx], all_state.lam[idx], all_state.d[idx])


def train_ngf(store: dict, cfg: dict, seed: int = 0, verbose: bool = True,
              estimator: str | None = None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    Sig, exog = prepare(store, cfg, estimator)
    T, N, _ = Sig.shape
    k = cfg["k"]
    tr_end, va_end = splits(T, cfg)
    all_obs = decompose(Sig, k, cfg["eig_floor"], cfg["resid_floor"])

    model = NGF(N, k, cfg).to(DTYPE)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"],
                           weight_decay=cfg["weight_decay"])
    plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=cfg.get("lr_plateau_factor", 0.5),
        patience=cfg.get("lr_plateau_patience", 4),
        min_lr=cfg.get("lr_min", 1e-5))
    warmup = cfg.get("warmup_epochs", 0)
    L = cfg["seq_len"]
    max_h = max(cfg["horizons"])
    B = cfg["batch_size"]
    steps_per_epoch = max(1, (tr_end - L - max_h) // (B * L // 4))

    best_val, best_state, patience = np.inf, None, 0
    n_skipped = 0
    history = []
    for epoch in range(cfg["epochs"]):
        model.train()
        # linear LR warmup over the first `warmup` epochs
        if warmup and epoch < warmup:
            scale = (epoch + 1) / warmup
            for g in opt.param_groups:
                g["lr"] = cfg["lr"] * scale
        ep_loss = 0.0
        for _ in range(steps_per_epoch):
            starts = np.random.randint(0, tr_end - L - max_h, size=B)
            idx = torch.as_tensor(starts)
            obs_seq = [_slice_state(all_obs, idx + t) for t in range(L)]
            x_seq = torch.stack([exog[idx + t] for t in range(L)], dim=1)
            Sigma_obs = torch.stack([Sig[idx + t] for t in range(L)], dim=1)
            Sigma_fut = torch.stack(
                [Sig[idx + L - 1 + h] for h in range(1, max_h + 1)], dim=1)
            loss, _ = sequence_loss(model, obs_seq, x_seq, Sigma_obs,
                                    cfg["horizons"], Sigma_fut)
            if not torch.isfinite(loss):
                n_skipped += 1          # skip pathological batch, keep going
                opt.zero_grad()
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),
                                           cfg["grad_clip_norm"])
            opt.step()
            ep_loss += loss.item()
        ep_loss /= steps_per_epoch

        # ── Validation: one-step QLIKE over the val region ───────────────
        val = _region_qlike(model, Sig, exog, cfg, tr_end, va_end)
        if epoch >= warmup:
            plateau.step(val)
        lr_now = opt.param_groups[0]["lr"]
        history.append({"epoch": epoch, "train_loss": ep_loss,
                        "val_qlike": val, "lr": lr_now,
                        "skipped_batches": n_skipped})
        if verbose:
            print(f"  epoch {epoch:03d} | train {ep_loss:.4f} | "
                  f"val QLIKE {val:.4f} | lr {lr_now:.1e}")
        if val < best_val - 1e-5:
            best_val, patience = val, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            patience += 1
            if patience >= cfg["early_stopping_patience"]:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {"history": history, "best_val_qlike": best_val, "seed": seed}


@torch.no_grad()
def _region_qlike(model, Sig, exog, cfg, lo, hi) -> float:
    from .state import qlike, reconstruct  # local to avoid cycle at import
    res = filter_series(model, Sig[: hi], exog[: hi], cfg,
                        horizons=(1,))
    # one_step[i] is the forecast of block i+2
    fc = res["one_step"]
    tgt_idx = np.arange(2, hi)
    m = (tgt_idx >= lo) & (tgt_idx < hi)
    H = fc[m]
    S = Sig[tgt_idx[m]]
    vals = []
    for i in range(len(H)):
        try:
            q = qlike(H[i: i + 1], S[i: i + 1]).item()
            vals.append(q)
        except Exception:
            pass
    return float(np.mean(vals)) if vals else np.inf


@torch.no_grad()
def ngf_forecasts(model, store: dict, cfg: dict,
                  estimator: str | None = None) -> dict:
    """Full-series forecasts in the shared alignment convention:
    {h: (T, N, N) array, entry t = forecast of block t issued at t - h}."""
    Sig, exog = prepare(store, cfg, estimator)
    T, N, _ = Sig.shape
    res = filter_series(model, Sig, exog, cfg, horizons=tuple(cfg["horizons"]))
    out = {h: np.full((T, N, N), np.nan) for h in cfg["horizons"]}
    one = res["one_step"].numpy()
    for i in range(one.shape[0]):
        out[1][i + 2] = one[i]
    for h in cfg["horizons"]:
        if h == 1:
            continue
        for tt, M in res["iterated"][h].items():
            out[h][tt] = M.numpy()
    return out, res
