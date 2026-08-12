# ngf2 — Closing the Compression Tax

Phase 2 of the NGF program. The v1 paper (**"The Representation
Floor"**, Nag & Choudhury, `github.com/rishovnag/ngf`) introduced a
one-forward-pass diagnostic that attributed the NGF–EWMA forecast gap
to the QLIKE cost of the rank-k-plus-diagonal observation family
itself — the **compression tax** (+0.85 QLIKE on the winning smoother
at h = 1, Panel A) — with the learned dynamics already at the
compressed-reference level. The diagnosis prescribes the fix: *pay
less of the tax*. This repository implements and pre-registers the two
prescriptions, and accompanies the v2 paper
(**"Closing the Compression Tax"**, in `paper/`, not tracked by git —
same convention as v1):

1. **NGF-FC — full-cone measurement fusion** (`ngf2/fusion.py`,
   `ngf2/anchors.py`). The factored Grassmann state becomes a *prior*
   rather than a constraint: the forecast is a gated combination, in
   the SPD cone, of the factored prediction and a trained full-cone
   smoothing anchor (the one-timescale limit of the SPD-SRU memory
   that already overtakes EWMA at h = 5 in v1). The forecaster family
   **nests both endpoints**: beta → 0 is exactly v1 NGF; beta → 1 with
   the linear anchor at gamma = 1 − λ is exactly the RiskMetrics EWMA
   baseline (asserted in tests to machine precision). The zero-
   initialized gain starts training midway between them.

2. **NGF-BR — banded / sector-block residual correction**
   (`ngf2/banded.py`). Puts a structured part of the discarded
   off-diagonal residual back: H = Σ(s) + τ·c·E with E a recursively
   smoothed masked residual and τ a Gershgorin damping factor that
   *guarantees* positive definiteness (closed-form bound
   min_i e^{d_i} on the factored prior's smallest eigenvalue).

Plus the diagnostic that prices any candidate family **before
training** (`ngf2/diagnostics.py`, `scripts/compute_family_tax.py`):
the family tax of Π_k, Π_k+band(b), Π_k+sector, and the identity map
on the reference forecaster's own output — forward passes only.

## Relationship to the parent repository

This repo nests inside the v1 repo (`ngf/ngf2/`) and imports the v1
package for geometry, state, baselines, evaluation, and the training
recipe — which is **deliberately unchanged in every optimization
hyperparameter** so that forecast differences are attributable to the
estimator family, not to tuning. The frozen v1 RCOV stores, seed
checkpoints, and loss series one level up are consumed read-only
(`../results/...`). The parent's `.gitignore` excludes `ngf2/`; the
two git histories are independent.

## Install

```bash
# from the parent (v1) repo root:
pip install -e .
# then from this directory:
pip install -e .[dev]
```

## Layout

```
ngf2/
  anchors.py       trained full-cone smoothing anchor (linear | log space);
                   linear at gamma = 1 - lambda == RiskMetrics EWMA
  fusion.py        ConeFusionFilter: factored prior + anchor + learned
                   fusion gain beta; PD by construction in both fuse
                   spaces; nests NGF (beta->0) and EWMA (beta->1)
  banded.py        band / sector-block masks, masked residual smoother,
                   Gershgorin PD safeguard (Prop. 2), amplitude + gain
  diagnostics.py   family-tax pricing of candidate families on a
                   reference forecaster (pre-training, forward passes)
  train.py         v1 recipe verbatim; two-stage (frozen v1 base) or
                   joint training; full-series fused forecasting
  config.py        v1 config + v2 keys; nested-repo path defaults
scripts/
  run_synthetic.py       v2 gate: tax ordering, EWMA-nesting to machine
                         precision, oracle band correction (must pass
                         before real-data training — v1 discipline)
  compute_family_tax.py  the prescription, priced: tax of Pi_k,
                         Pi_k+band(b), Pi_k+sector, identity on EWMA
  run_experiments.py     train fc | br | fcbr (5 seeds), score vs EWMA +
                         frozen v1 loss series, DM/MCS/GMV/readouts
  make_tables.py         paper tables from results; writes clearly
                         marked placeholders where results don't exist
configs/                 frozen experiment configurations (Panels A, B;
                         joint and frozen-base recipes)
tests/                   nesting propositions, PD guarantees, masks,
                         family-tax invariants, end-to-end smoke
paper/                   the v2 manuscript (not tracked by git)
```

## Reproduction order

```bash
pytest                                        # all invariants
python scripts/run_synthetic.py               # gate — must pass first
python scripts/compute_family_tax.py          # Table II input: the
                                              #   prescription, priced
python scripts/run_experiments.py --config configs/panel_a_fc.yaml \
    --tag fc_main --reuse-v1-losses ../results/main_v2
python scripts/run_experiments.py --config configs/panel_a_br.yaml \
    --tag br_main --reuse-v1-losses ../results/main_v2
python scripts/run_experiments.py --config configs/panel_a_fcbr.yaml \
    --tag fcbr_main --reuse-v1-losses ../results/main_v2
python scripts/run_experiments.py --config configs/panel_a_fc_frozen.yaml \
    --tag fc_frozen --reuse-v1-losses ../results/main_v2   # ablation
python scripts/run_experiments.py --config configs/panel_b_fc.yaml \
    --tag fc_panelB                                        # replication
python scripts/make_tables.py                 # paper/table_v2_*.tex
```

## Pre-registered success criterion (stated before any v2 training)

The v2 claim is supported iff **NGF-FC improves QLIKE over the
RiskMetrics EWMA at h = 1 on Panel A with DM significance at the 5%
level and joins the Model Confidence Set in at least two of three
chronological sub-periods** (the exact criterion v1 failed, on the
same frozen data, splits, and inference design). Secondary,
falsifiable, reported regardless of outcome: (a) h = 5 NGF-FC is not
significantly worse than SPD-SRU (the uncompressed reference v1
added); (b) the factor-coherence readout AUC of the fused filter's
subspace is within 0.02 of v1's 0.780 (the interpretable state must
not be sacrificed for the forecast win); (c) Panel B replication,
reported per-panel with the same honesty rules as v1. The nesting
property makes the mechanism auditable: if trained beta collapses to 1
the win is EWMA's, not the filter's — we commit to reporting the
learned beta/gamma paths either way.

## Honest caveats, up front

- The anchor at init *is* EWMA; the null result "beta trains to 1 and
  nothing beats the anchor alone" is a possible outcome and would be
  reported as such (it would still localize the remaining gap in the
  *dynamics* of the uncompressed component, sharpening v1's verdict).
- The Gershgorin safeguard τ is treated as a constant in the backward
  pass; its activation rate is logged per seed and reported.
- `Pi_k + band` uses the greedy factored part (top-k eigenvectors),
  not the family-optimal projection — the v1 caveat applies unchanged.
- Panel B sector labels follow the panel ordering in
  `configs/panel_b_fc.yaml`; the sector-block mask is pre-registered
  on both panels before any v2 training run.

License: MIT. Cite via `CITATION.cff`.
