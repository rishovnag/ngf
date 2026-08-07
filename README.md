# ngf — Neural Geodesic Filtering

Code accompanying **"Neural Geodesic Filtering: Learning Riemannian
State Dynamics for Realized Covariance Forecasting"** (Nag &
Choudhury, submitted to IEEE Transactions on Signal Processing). Every
number in the paper's tables is produced by this package from a frozen
results store (see Reproduction order below); nothing is typed by
hand. License: MIT. Cite via `CITATION.cff`.

A recurrent state-space model whose latent state lives on
Gr(N, k) × ℝᵏ × ℝᴺ (factor subspace, log eigenvalues, log idiosyncratic
variances), with a **learned tangent-space transition** mapped back by
the Grassmann exponential map and a **learned geodesic measurement
gain**. Forecasts are positive definite by construction; the model is
trained end-to-end against a single proxy-robust QLIKE loss.

The paper also introduces the **representation-floor diagnostic**: to
attribute a forecast gap to the state family versus the learned
dynamics, compress a reference forecaster's output through the model's
own observation map Π_k and compare. It applies to any factored-state
manifold filter and costs one forward pass
(`scripts/compute_repr_floor.py`).

## Layout

```
ngf/
  geometry.py     Grassmann Log/Exp/dist/Procrustes; SPD LE + AI metrics
  state.py        Σ(s) reconstruction (PD by construction), Π obs map, QLIKE
  model.py        NGF: GRU dynamics, horizontal heads, gain network, filter
  data.py         minute panel -> RCOV store; audit; events; exog features
  baselines.py    EWMA, DCC-GARCH, DCC-NL (LW2020 analytical nonlinear
                  shrinkage target), HAR-DRD, Ledoit-Wolf, geodesic RW,
                  GROUSE, PETRELS (trackers slotted into the NGF state
                  family), SPD-SRU (manifold-deep-learning baseline:
                  BiMap transforms + multi-timescale Frechet-mean
                  recurrence, LE metric, PD by construction),
                  parameter-matched vech-GRU
  evaluation.py   QLIKE series, DM (NW-HAC), MCS with per-model
                  elimination p-values (block bootstrap), GMV, CUSUM,
                  projection-residual readouts
  train.py        sequence training, splits, full-series forecasting
  synthetic.py    planted Gr(8,2) validation (Fig. 3)
scripts/
  build_rcov.py          data/{SYM}_minute.csv -> results/rcov_store.npz
  run_synthetic.py       Sec. VI-A checks (gates real-data training)
  run_experiments.py     NGF (5 seeds) + all baselines + DM/MCS/GMV/readouts
                         (--reuse-ngf TAG to keep frozen NGF forecasts;
                          --skip-dcc, --skip-trackers, --skip-spdsru to
                          iterate faster)
  run_ablations.py       Table IV (frozen configs in configs/ablations/)
  compute_repr_floor.py  representation floor: oracle floor F_k and the
                         compressed-EWMA frontier Π_k(EWMA), both horizons,
                         with DM tests vs NGF (paper Table tab:floor)
  tracker_readout.py     projection-residual AUC on a tracker's subspace
  readout_inference.py   block-bootstrap CIs for the paired coherence-AUC
                         differences (test + validation+test panels)
  benchmark_complexity.py  measured per-block wall-clock at
                         N = 15/30/60/120 (paper's complexity table)
  make_tables.py         compiles every paper table from the results store
  export_figure_data.py  Fig. 1 / Fig. 3 data
  recompute_readouts.py  rebuild readouts from saved seed weights
  check_level_bias.py    validation-only forecast-level bias diagnostic
configs/ablations/       frozen ablation configurations (Table IV rows)
events/registry.yaml     hand-labeled stress-event registry (edit freely;
                         all detection metrics recompute from this file)
tests/                   Exp∘Log=id, horizontality, gauge invariance,
                         PD-by-construction, QLIKE properties, DM/MCS
                         sanity, nonlinear-shrinkage properties, tracker
                         planted-subspace recovery, floor invariants
```

Figure/table data for the manuscript is exported to a local `paper/`
directory by `make_tables.py` and `export_figure_data.py`; that
directory (and the manuscript itself) is not part of the repository.

## Data

Place one CSV per symbol at `data/{SYMBOL}_minute.csv` with columns
`date` (`%Y-%m-%d %H:%M:%S`), `open, high, low, close, volume` at
1-minute resolution for the 15 NSE symbols in `ngf/config.py`
(editable). Raw NSE minute bars are license-restricted and are not
redistributed here. The derived, frozen results store
(`rcov_store.npz`: per-block RCOV under three estimators, block
returns, exogenous features) and the trained seed checkpoints are
published as a GitHub Release asset so that every table reproduces
without the raw data.

## Reproduction order

```bash
pip install -e .[dev]
pytest                                   # geometry/state/filter/baseline tests
python scripts/run_synthetic.py          # Sec. VI-A — must pass before real data
python scripts/build_rcov.py             # targets + audit + conditioning report
                                         # (or download rcov_store.npz from the
                                         #  release into results/)
python scripts/run_experiments.py --tag main            # main results (5 seeds)
python scripts/run_ablations.py                         # Table IV
python scripts/compute_repr_floor.py --tag main         # floor + Π_k(EWMA)
python scripts/tracker_readout.py --tag main --method petrels
python scripts/tracker_readout.py --tag main --method grouse
python scripts/readout_inference.py --tag main          # AUC bootstrap CIs
python scripts/benchmark_complexity.py                  # cost table
python scripts/make_tables.py --tag main                # paper/table_*.csv|.tex
python scripts/export_figure_data.py                    # paper/fig*.csv
```

To evaluate new baselines against previously trained NGF forecasts
(as the paper's revision baselines were), pass
`--reuse-ngf OLD_TAG` to `run_experiments.py`; the NGF per-block loss
series are then byte-identical to the frozen run.

## Recipe v2 (changes from v1, all documented)

After the first full run on the real panel, three defects were fixed —
each is a methodology repair, not outcome tuning, and the v1 results
are kept for comparison:

1. **Training stability**: v1 (lr 1e-3, clip 5.0, patience 10) left 2/5
   seeds effectively untrained. v2: lr 3e-4 with 5-epoch warmup,
   ReduceLROnPlateau, clip 1.0, patience 15, LayerNorm on the GRU input
   features, non-finite-batch guard. Architecture and loss unchanged.
2. **Fair Euclidean control**: the v1 raw-vech GRU degenerated (72-92%
   eigenvalue-repair rates) — uninformative as the "learning without
   geometry" cell. v2 default trains the control on log-Cholesky
   coordinates with the SAME QLIKE loss as NGF (PD by
   parameterization). `vech_coords: raw` keeps the v1 control.
3. **Readout calibration**: CUSUM (kappa, h) swept on the VALIDATION
   region only (frozen for test); the projection-residual ROC is
   reported in both directions (stress *tightens* factor structure —
   the factor-coherence reading). The geodesic drift baseline uses
   bounded extrapolation instead of the v1 linear-in-h factor.

## Revision baselines and diagnostics (disclosed as post-hoc)

DCC-NL, GROUSE, PETRELS, and SPD-SRU, plus the representation-floor,
readout-inference, and complexity diagnostics, were added after the
pre-registered evaluation and are disclosed as such in the paper
(Sec. VI-D). They run under the unchanged protocol against the frozen
pre-registered NGF forecasts. Tracker hyperparameters are selected on
the validation region only, over log grids widened until the optimum
is interior (GROUSE step η = 300 — its rotation angle is η·‖r‖·‖p‖ and
RCOV-scale pseudo-observations have norm ~1e-2, so useful η is O(1e2);
PETRELS forgetting 0.995). One post-hoc baseline changed a headline
fact and the paper reports it prominently: SPD-SRU — full-cone,
uncompressed, trained memory — overtakes EWMA at the daily horizon,
exactly the behavior the representation-floor diagnostic predicts;
the "memoryless smoothing unbeaten" boundary is therefore stated as
horizon-specific throughout.

## Notes and honest caveats

- **Numerics.** The arccos in principal angles is clamped with a
  dtype-aware epsilon (distance floor ≈ √(2ε)); Exp/Log use a safe-where
  small-step branch to avoid degenerate-SVD backward NaNs at the
  zero-initialized heads. All geometry runs in float64.
- **Representation floor is measured, not assumed.** F_k is *not*
  monotone in k on factor-free matrices (Π is the greedy top-k
  eigendecomposition, not the family-optimal projection) — the tests
  document this deliberately.
- **Proxy conditioning.** `build_rcov.py` reports min-eigenvalue and
  condition-number quantiles per estimator and the fraction of proxies
  that needed PD flooring.
- **SPD metric ablation (LE vs AI).** The filter fuses eigenvalues
  linearly in log space (the LE geodesic). A full AI-metric variant of
  the fusion is not implemented; `spd_geodesic(..., metric="AI")` is
  provided and unit-tested for evaluation-side comparisons.
- **DCC / DCC-NL** are fit on block returns with variance targeting and
  scalar dynamics (Nelder-Mead MLE); they are the slowest baselines
  (`--skip-dcc` to omit during iteration). At N = 15 the nonlinear
  shrinkage correction to the correlation target is negligible — this
  is a property of the panel size, reported as such in the paper.
- **vech-GRU** is parameter-matched to NGF by hidden-size search; the
  log-Cholesky control's repair rate is structurally zero, the raw
  control's repair rate is reported in `summary.json`.
