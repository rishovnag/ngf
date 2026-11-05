"""Training engine for the v2 estimators.

Deliberately identical to the v1 recipe (ngf.train) in every
optimization hyperparameter — lr, warmup, plateau decay, clipping,
TBPTT window, early stopping, seeds, splits — so that any forecast
difference is attributable to the estimator family, not to tuning.
Supports the two-stage recipe: load frozen v1 per-seed checkpoints as
the base filter and train only the fusion parameters (freeze_base),
or train everything jointly from scratch.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch

from ngf.state import decompose, qlike
from ngf.train import prepare, splits, _slice_state

from .fusion import ConeFusionFilter, filter_series_fused

DTYPE = torch.float64


def build_model(N: int, cfg: dict, seed: int) -> ConeFusionFilter:
    """Construct the variant's model, resolving the variant shorthand and
    optionally loading a frozen v1 base checkpoint."""
    cfg = dict(cfg)
    if cfg["variant"] == "br":
        cfg["fixed_beta"] = 0.0          # pure banded correction, no anchor
        cfg["band_enabled"] = True
    elif cfg["variant"] == "fcbr":
        cfg["band_enabled"] = True
    elif cfg["variant"] == "fc":
        cfg["band_enabled"] = False
    model = ConeFusionFilter(N, cfg["k"], cfg).to(DTYPE)
    ck_dir = cfg.get("base_checkpoint_dir")
    if ck_dir:
        path = Path(ck_dir) / f"ngf_seed{seed}.pth"
        state = torch.load(path, map_location="cpu")
        model.base.load_state_dict(state)
    return model


def train_fusion(store: dict, cfg: dict, seed: int = 0, verbose: bool = True,
                 estimator: str | None = None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    Sig, exog = prepare(store, cfg, estimator)
    T, N, _ = Sig.shape
    k = cfg["k"]
    tr_end, va_end = splits(T, cfg)
    all_obs = decompose(Sig, k, cfg["eig_floor"], cfg["resid_floor"])

    model = build_model(N, cfg, seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=cfg["lr"],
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
        if warmup and epoch < warmup:
            scale = (epoch + 1) / warmup
            for g in opt.param_groups:
                g["lr"] = cfg["lr"] * scale
        ep_loss, ep_beta = 0.0, 0.0
        for _ in range(steps_per_epoch):
            starts = np.random.randint(0, tr_end - L - max_h, size=B)
            idx = torch.as_tensor(starts)
            obs_seq = [_slice_state(all_obs, idx + t) for t in range(L)]
            x_seq = torch.stack([exog[idx + t] for t in range(L)], dim=1)
            Sigma_obs = torch.stack([Sig[idx + t] for t in range(L)], dim=1)
            Sigma_fut = torch.stack(
                [Sig[idx + L - 1 + h] for h in range(1, max_h + 1)], dim=1)
            loss, info = model.sequence_loss(obs_seq, x_seq, Sigma_obs,
                                             cfg["horizons"], Sigma_fut)
            if not torch.isfinite(loss):
                n_skipped += 1
                opt.zero_grad()
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip_norm"])
            opt.step()
            ep_loss += loss.item()
            ep_beta += info["mean_beta"]
        ep_loss /= steps_per_epoch
        ep_beta /= steps_per_epoch

        val = _region_qlike_fused(model, Sig, exog, cfg, tr_end, va_end)
        if epoch >= warmup:
            plateau.step(val)
        lr_now = opt.param_groups[0]["lr"]
        history.append({"epoch": epoch, "train_loss": ep_loss,
                        "val_qlike": val, "lr": lr_now,
                        "mean_beta": ep_beta,
                        "gamma": model.anchor.gamma().item(),
                        "skipped_batches": n_skipped})
        if verbose:
            print(f"  epoch {epoch:03d} | train {ep_loss:.4f} | "
                  f"val QLIKE {val:.4f} | beta {ep_beta:.3f} | "
                  f"gamma {model.anchor.gamma().item():.4f} | lr {lr_now:.1e}")
        if val < best_val - 1e-5:
            best_val, patience = val, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            patience += 1
            if patience >= cfg["early_stopping_patience"]:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {"history": history, "best_val_qlike": best_val,
                   "seed": seed}


@torch.no_grad()
def _region_qlike_fused(model, Sig, exog, cfg, lo, hi) -> float:
    res = filter_series_fused(model, Sig[: hi], exog[: hi], cfg,
                              horizons=(1,))
    fc = res["one_step"]                       # forecast of blocks 2..hi-1
    tgt_idx = np.arange(2, hi)
    m = (tgt_idx >= lo) & (tgt_idx < hi)
    H = fc[m]
    S = Sig[tgt_idx[m]]
    vals = []
    for i in range(len(H)):
        try:
            vals.append(qlike(H[i: i + 1], S[i: i + 1]).item())
        except Exception:
            pass
    return float(np.mean(vals)) if vals else np.inf


@torch.no_grad()
def fusion_forecasts(model, store: dict, cfg: dict,
                     estimator: str | None = None):
    """Full-series forecasts in the shared v1 alignment convention:
    {h: (T, N, N), entry t = forecast of block t issued at t - h}."""
    Sig, exog = prepare(store, cfg, estimator)
    T, N, _ = Sig.shape
    res = filter_series_fused(model, Sig, exog, cfg,
                              horizons=tuple(cfg["horizons"]))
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
