# ngf2 — Stage 3: forecast combination and banded correction

Stage-3 package and drivers of the consolidated `ngf` repository. The
paper is

> Nag, R. and Choudhury, S. (2026). *Beating exponential smoothing
> with a learned factor-subspace filter: rank-truncation loss and
> forecast combination for realized covariance.* Under review at
> Studies in Nonlinear Dynamics & Econometrics.

Stage 1 (the filter, the benchmarks, the rank-truncation benchmark)
lives one level up in the `ngf` package. This package imports it for
geometry, state, benchmarks, evaluation, and the estimation recipe,
which is deliberately unchanged in every optimization hyperparameter
so that forecast differences are attributable to the estimator family
and not to tuning. The frozen Stage-1 stores, checkpoints, and loss
series one level up (`../results/...`) are consumed read-only.

This directory was developed as a nested repository with its own git
history. It is now part of the single repository; its commits are
preserved as a subtree merge. The identifiers in the code keep the
wording of that period (cone fusion, anchor, gate, family tax,
pre-registered). The terminology map to the paper is in the top-level
README.

## What is here

1. **NGF-FC — forecast combination with a full-covariance smoother**
   (`ngf2/fusion.py`, `ngf2/anchors.py`). The forecast is a convex
   combination, in the SPD cone, of the filter's factored prediction
   and a trained full-covariance smoother. The family nests both
   endpoints: β → 0 is exactly Stage-1 NGF; β → 1 with the linear
   smoother at γ = 1 − λ is exactly RiskMetrics EWMA (asserted in the
   tests to machine precision). Two recipes: *joint* (backbone and
   combination estimated together; the pre-specified headline) and
   *frozen* (published Stage-1 backbone; only the smoother and the
   weight are estimated; the recommended recipe).

2. **NGF-BR — sector-banded residual correction** (`ngf2/banded.py`).
   H = Σ(s) + τ·c·E with E a recursively smoothed masked residual and
   τ a Gershgorin damping factor that guarantees positive definiteness.

3. **Screening** (`ngf2/diagnostics.py`, `scripts/compute_family_tax.py`).
   The rank-truncation loss of Π_k, Π_k + band(b), Π_k + sector, and
   the identity map, priced on the reference forecaster's own output
   before any estimation.

4. **Analyses added for the SNDE version** (all from the frozen
   stores; nothing re-estimated except SPD-SRU where stated):
   `fixed_beta_control.py` (constant-weight control),
   `mcs_full.py` (confidence sets against all fourteen benchmarks),
   `placebo_combinations.py` (each benchmark combined with EWMA under
   the same constant-weight recipe), `extra_losses.py` (Frobenius loss
   and the Engle–Colacito test on GMV variances), and `rank_curve.py`
   with the `panel_a_fc_frozen_k{2,4,5,6}.yaml` configurations (the
   rank sweep of the frozen combination).

## Layout

```
ngf2/
  anchors.py       full-covariance smoother (linear | log space);
                   linear at gamma = 1 - lambda == RiskMetrics EWMA
  fusion.py        ConeFusionFilter: factored prior + smoother + learned
                   weight beta; PD by construction; nests NGF and EWMA
  banded.py        band / sector-block masks, masked residual smoother,
                   Gershgorin PD safeguard, amplitude + gain
  diagnostics.py   rank-truncation loss of candidate families on a
                   reference forecaster (forward passes only)
  train.py         Stage-1 recipe verbatim; frozen-backbone or joint
                   estimation; full-series combined forecasting
  config.py        Stage-1 config + Stage-3 keys; path defaults
scripts/
  run_synthetic.py          gate: loss ordering, EWMA nesting to machine
                            precision, oracle band correction
  compute_family_tax.py     screening table (paper Table 7)
  run_experiments.py        estimate fc | br | fcbr (5 seeds), score against
                            EWMA and the frozen Stage-1 loss series;
                            DM / MCS / GMV / readouts
  export_beta_paths.py      per-seed weight and forgetting-rate paths
  make_tables.py            table_v2_main, _dm, _seeds, _gmv, _beta,
                            _readouts, _tax, _taxfull
  fixed_beta_control.py     constant-weight control on the frozen filter
  mcs_full.py               MCS vs all benchmarks: per-estimator and joint
                            designs (paper Table 2 and appendix)
  placebo_combinations.py   placebo combinations (paper Table 9, Fig. 13)
  extra_losses.py           Frobenius loss (appendix) and Engle-Colacito
                            test (paper Table 4)
  rank_curve.py             rank sweep of the frozen combination
                            (paper Fig. 9 and appendix)
configs/                    frozen configurations: panel_a_fc (joint headline),
                            panel_a_fc_frozen, panel_a_fc_frozen_k{2,4,5,6},
                            panel_a_br, panel_a_fcbr, panel_b_fc
tests/                      nesting propositions, PD guarantees, masks,
                            screening invariants, end-to-end smoke
results/                    FROZEN stores: fc_main, fc_frozen, fc_frozen_k*,
                            br_main, fcbr_main, panelB/fc_panelB, family_tax,
                            fixed_beta, mcs_full, placebo, extra_losses,
                            rank_curve
```

## Install and run

```bash
pip install -e ..        # Stage-1 package from the repository root
pip install -e .[dev]    # this package
```

The full reproduction order, with the table that each step fills, is
in the top-level README ("Stage 3").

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

The section above is reproduced verbatim from the first commit of
this directory (2026-08-10), before the first Stage-3 estimation. The
outcome is reported in the paper: the primary criterion is met; (a)
is met; (b) fails under the joint recipe (AUC 0.716) and is met under
the frozen recipe (0.780); (c) replicates at h = 1 and ties at h = 5.

## Honest caveats, up front

- The smoother at initialization *is* EWMA; the null result "β trains
  to 1 and nothing beats the smoother alone" was a possible outcome
  and would have been reported as such.
- The Gershgorin safeguard τ is treated as a constant in the backward
  pass; its activation rate is logged per seed.
- `Π_k + band` uses the greedy factored part (top-k eigenvectors), not
  the family-optimal projection — the Stage-1 caveat applies unchanged.
- Panel B sector labels follow the panel ordering in
  `configs/panel_b_fc.yaml`; the sector-block mask was fixed on both
  panels before any Stage-3 estimation.

License: MIT (repository root). Cite via the root `CITATION.cff`.
