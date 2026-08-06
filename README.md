# ngf — Neural Geodesic Filtering

Code accompanying **"Neural Geodesic Filtering: Learning Riemannian
State Dynamics for Realized Covariance Forecasting"** (draft, IEEE
TNNLS). Every number in the paper's tables is produced by this package
from the results store (see Reproduction order below). License: MIT.
Cite via `CITATION.cff`.

A recurrent state-space model whose latent state lives on
Gr(N, k) × ℝᵏ × ℝᴺ (factor subspace, log eigenvalues, log idiosyncratic
variances), with a **learned tangent-space transition** mapped back by the
Grassmann exponential map and a **learned geodesic measurement gain**.
Forecasts are positive definite by construction; the model is trained
end-to-end against a single proxy-robust QLIKE loss.

## Layout

```
ngf/
  geometry.py     Grassmann Log/Exp/dist/Procrustes; SPD LE + AI metrics
  state.py        Σ(s) reconstruction (PD by construction), Π obs map, QLIKE
  model.py        NGF: GRU dynamics, horizontal heads, gain network, filter
  data.py         minute panel -> RCOV store; audit; events; exog features
  baselines.py    EWMA, DCC-GARCH, HAR-DRD, Ledoit-Wolf, geodesic RW, vech-GRU
  evaluation.py   QLIKE series, DM (NW-HAC), MCS (block bootstrap), GMV, CUSUM
  train.py        sequence training, splits, full-series forecasting
  synthetic.py    planted Gr(8,2) validation (Fig. 3)
scripts/
  build_rcov.py          data/{SYM}_minute.csv -> results/rcov_store.npz
  run_synthetic.py       Sec. VI-A checks (gates real-data training)
  run_experiments.py     NGF (5 seeds) + baselines + DM/MCS/GMV/readouts
  run_ablations.py       Table IV (frozen configs in configs/ablations/)
  make_tables.py         compiles paper Tables I-VI from the results store
  export_figure_data.py  Fig. 1 / Fig. 3 data
  recompute_readouts.py  rebuild readouts from saved seed weights
  check_level_bias.py    validation-only forecast-level bias diagnostic
events/registry.yaml     hand-labeled stress-event registry (edit freely)
tests/                   Exp∘Log=id, horizontality, gauge invariance,
                         PD-by-construction, QLIKE properties, DM/MCS sanity
```

Figure/table data for the manuscript is exported to a local `paper/`
directory by `make_tables.py` and `export_figure_data.py`; that
directory is not part of the repository.

## Data

Place one CSV per symbol at `data/{SYMBOL}_minute.csv` with columns
`date` (`%Y-%m-%d %H:%M:%S`), `open, high, low, close, volume` at 1-minute
resolution for the 15 NSE symbols in `ngf/config.py` (editable). The
event registry assumes coverage ≈ 2018 → 2025.

## Reproduction order

```bash
pip install -e .[dev]
pytest                                   # geometry/state/filter unit tests
python scripts/run_synthetic.py          # Sec. VI-A — must pass before real data
python scripts/build_rcov.py             # targets + audit + conditioning report
python scripts/run_experiments.py        # main results (5 seeds)
python scripts/run_ablations.py          # Table IV
python scripts/make_tables.py            # paper/table_*.csv|.tex
python scripts/export_figure_data.py     # paper/fig*.csv
```

Every `—` in the manuscript is filled by `make_tables.py` from the
results store; nothing is typed by hand.

## Recipe v2 (changes from v1, all documented)

After the first full run on the real panel, three defects were fixed —
each is a methodology repair, not outcome tuning, and the v1 results are
kept for comparison:

1. **Training stability**: v1 (lr 1e-3, clip 5.0, patience 10) left 2/5
   seeds effectively untrained (best val at epoch 0-1, then divergence).
   v2: lr 3e-4 with 5-epoch warmup, ReduceLROnPlateau, clip 1.0,
   patience 15, LayerNorm on the GRU input features, non-finite-batch
   guard. Architecture and loss unchanged.
2. **Fair Euclidean control**: the v1 raw-vech GRU degenerated (72-92%
   eigenvalue-repair rates, QLIKE ~1e7) — uninformative as the
   "learning without geometry" cell. v2 default trains the control on
   log-Cholesky coordinates with the SAME QLIKE loss as NGF (PD by
   parameterization). `vech_coords: raw` keeps the v1 control for the
   appendix.
3. **Readout calibration**: CUSUM (kappa, h) now swept on the VALIDATION
   region only (frozen for test); the projection-residual ROC is
   reported in both directions after the v1 finding that stress
   *tightens* factor structure (factor-coherence AUC). The geodesic
   drift baseline uses bounded (damped) extrapolation instead of the v1
   linear-in-h factor that made it a strawman at h=5.

## Notes and honest caveats

- **Numerics.** The arccos in principal angles is clamped with a
  dtype-aware epsilon (distance floor ≈ √(2ε)); Exp/Log use a safe-where
  small-step branch to avoid degenerate-SVD backward NaNs at the
  zero-initialized heads. All geometry runs in float64.
- **Proxy conditioning.** `build_rcov.py` reports min-eigenvalue and
  condition-number quantiles per estimator and the fraction of proxies
  that needed PD flooring — report these alongside Table I.
- **SPD metric ablation (LE vs AI).** In the factored state the metric
  enters through the eigenvalue channel, which the filter fuses linearly
  in log space (the LE geodesic). A full AI-metric variant of the fusion
  is not yet implemented; `spd_geodesic(..., metric="AI")` is provided
  and unit-tested for the evaluation-side comparisons.
- **DCC** is fit on block returns with variance targeting and scalar
  dynamics (Nelder-Mead MLE); it is the slowest baseline
  (`--skip-dcc` to omit during iteration).
- **vech-GRU** trains on standardized vech coordinates with MSE
  (indefinite outputs make QLIKE undefined — that is the point of the
  control), is parameter-matched to NGF by hidden-size search, and its
  eigenvalue-repair rate at evaluation is reported in `summary.json`.
