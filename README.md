# ngf — forecasting intraday realized covariance

Code, realized-covariance stores, estimated weights and results for

> Nag, R. and Choudhury, S. (2026). **Forecasting intraday realized
> covariance: seasonal adjustment, forecast combination, and the
> contribution of learned manifold filters.** Submitted to *Studies in
> Nonlinear Dynamics & Econometrics*.

The paper asks what improves on exponential smoothing when the realized
covariance matrix of intraday blocks is forecast, on three panels of NSE
equities (15 large caps, 15 mid caps, and the 30 names pooled) and at two
horizons. Every table, figure and number of the paper is written by the
scripts of this repository from the files under `results/`.

License: MIT. Cite via `CITATION.cff`.

## Layout

```
ngf/                     the package
  config.py              defaults (Panel A) and YAML overrides with `extends:`
  data.py                minute bars -> store; the intraday level factor
  geometry.py, state.py  Grassmann maps; the rank-k factor state and QLIKE
  model.py, train.py     the factor-subspace filter (NGF) and its estimation
  fusion.py              the fused filter (NGF-FC): filter + estimated smoother
  baselines.py           EWMA, diurnal EWMA, DCC, DCC-NL, Cholesky-HAR,
                         Ledoit-Wolf, geodesic random walk, GROUSE, PETRELS,
                         Euclidean vech-GRU, SPD-SRU
  evaluation.py          QLIKE series, Diebold-Mariano test, model confidence set
  forecast_store.py      forecasts on disk (lower triangle, float64)
  labels.py              names shown in tables
scripts/
  build_rcov.py          1  minute bars -> results/panelX/rcov_store.npz
  run_experiments.py     2  the single forecasters of a panel
  run_fused.py           3  the fused filter
  combination_analysis.py  4  combinations, losses, tests, portfolios
  paper_mcs.py           5  the confidence sets reported in the paper
  make_paper_tables.py   6  tables and in-text numbers of the paper
  make_paper_figures.py  7  figures of the paper
configs/                 one file per panel and run (see below)
tests/                   64 tests (`pytest`)
results/                 stores, weights, loss series, combination outputs
```

## Install

```bash
pip install -e ".[dev,paper]"
pytest
```

Python 3.10 or later; PyTorch on CPU is sufficient. All geometry runs in
double precision.

## Data

The NSE minute bars were used under a commercial license and are not
distributed (`data/{SYMBOL}_minute.csv`, ignored by git). Everything
derived from them is: `results/panelX/rcov_store.npz` holds, for every
intraday block, the subsampled five-minute realized covariance (`rcov`),
the block return, the four exogenous features and the calendar;
`conditioning.csv`, `audit.csv` and `panel_summary.csv` describe the
build. Sessions are aligned across the names of a panel, so the store of
Panel C is built from the minute bars and is not the union of the other
two.

## Results directory

```
results/panelA/                  (panelB has the same layout)
  rcov_store.npz ...             the store and its build reports
  original/                      single forecasters, original covariance
  seasonal/                      single forecasters, deseasonalized covariance
  cap300_vech/, cap300_spdsru/   the two estimated benchmarks, original
                                 covariance, limit of 300 epochs
  fc_original/                   fused filter, joint recipe, original covariance
  fc_seasonal/                   fused filter, joint recipe, deseasonalized
  fc_frozen_seasonal/            fused filter, frozen recipe, deseasonalized
  combinations/                  output of scripts 4 and 5 for the panel
results/panelC/                  seasonal/, fc_frozen_seasonal/, combinations/
```

A run directory holds `config_snapshot.json`, `summary.json`, the weights
of the filter (`ngf_seed{s}.pth`) or of the fused filter
(`fc_seed{s}.pth`), training histories, the test QLIKE of every seed and
block (`*_per_seed.npy`) and of every model (`qlike_{model}_h{h}.csv`).
The forecasts themselves (`forecasts/`, 50 MB to 900 MB per run) are not
under version control; see "Regenerating the forecasts".

## Reproducing the paper

Steps 6 and 7 need only this repository. Steps 4 and 5 need the
forecasts. Steps 2 and 3 re-estimate the models. Step 1 needs the minute
bars.

```bash
# 1  stores (needs data/)
python scripts/build_rcov.py --config configs/panel_a.yaml
python scripts/build_rcov.py --config configs/panel_b.yaml
python scripts/build_rcov.py --config configs/panel_c.yaml

# 2  single forecasters
python scripts/run_experiments.py --config configs/panel_a.yaml --tag original
python scripts/run_experiments.py --config configs/panel_a_seasonal.yaml --tag seasonal
python scripts/run_experiments.py --config configs/panel_b.yaml --tag original
python scripts/run_experiments.py --config configs/panel_b_seasonal.yaml --tag seasonal
python scripts/run_experiments.py --config configs/panel_c_seasonal.yaml --tag seasonal

# 3  fused filter (the frozen recipe reads the filter of the seasonal run)
python scripts/run_fused.py --config configs/panel_a_fc.yaml --tag fc_original
python scripts/run_fused.py --config configs/panel_a_fc_seasonal.yaml --tag fc_seasonal
python scripts/run_fused.py --config configs/panel_a_fc_frozen_seasonal.yaml --tag fc_frozen_seasonal
python scripts/run_fused.py --config configs/panel_b_fc.yaml --tag fc_original
python scripts/run_fused.py --config configs/panel_b_fc_seasonal.yaml --tag fc_seasonal
python scripts/run_fused.py --config configs/panel_b_fc_frozen_seasonal.yaml --tag fc_frozen_seasonal
python scripts/run_fused.py --config configs/panel_c_fc_frozen_seasonal.yaml --tag fc_frozen_seasonal

# 4  combination analysis
python scripts/combination_analysis.py --config configs/panel_a.yaml --run results/panelA/original --also-run results/panelA/seasonal=seasonal --reference "NGF-FC=results/panelA/fc_original" --reference "NGF-FC (seasonal)=results/panelA/fc_seasonal::NGF-FC" --reference "NGF-FC (frozen, seasonal)=results/panelA/fc_frozen_seasonal::NGF-FC"
python scripts/combination_analysis.py --config configs/panel_b.yaml --run results/panelB/original --also-run results/panelB/seasonal=seasonal --reference "NGF-FC=results/panelB/fc_original" --reference "NGF-FC (seasonal)=results/panelB/fc_seasonal::NGF-FC" --reference "NGF-FC (frozen, seasonal)=results/panelB/fc_frozen_seasonal::NGF-FC"
python scripts/combination_analysis.py --config configs/panel_c.yaml --run results/panelC/seasonal --reference "NGF-FC (frozen, seasonal)=results/panelC/fc_frozen_seasonal::NGF-FC"

# 5  confidence sets of the paper
python scripts/paper_mcs.py --config configs/panel_a.yaml
python scripts/paper_mcs.py --config configs/panel_b.yaml
python scripts/paper_mcs.py --config configs/panel_c.yaml

# 6, 7  tables, numbers and figures (into the manuscript directory)
python scripts/make_paper_tables.py --out paper/snde-submission
python scripts/make_paper_figures.py --dir paper/snde-submission
```

The robustness check of the epoch limit (Supplementary Material,
Section S2):

```bash
python scripts/run_experiments.py --config configs/panel_a_cap300.yaml --tag cap300_vech --controls-only --skip-spdsru
python scripts/run_experiments.py --config configs/panel_a_cap300.yaml --tag cap300_spdsru --controls-only --skip-vech
python scripts/run_experiments.py --config configs/panel_b_cap300.yaml --tag cap300_vech --controls-only --skip-spdsru
```

### Regenerating the forecasts

The filter and the fused filter are regenerated from their stored
weights without estimation; the two estimated benchmarks have no stored
weights and are re-estimated (seeds are fixed).

```bash
python scripts/run_experiments.py --config configs/panel_a_seasonal.yaml --tag seasonal --reuse-ngf seasonal
python scripts/run_fused.py --config configs/panel_a_fc_frozen_seasonal.yaml --tag fc_frozen_seasonal --reuse fc_frozen_seasonal
```

`combination_analysis.py` checks that the forecasts it reads reproduce
the stored loss series of every model before it uses them.

## What the scripts compute

- **Intraday level factor.** `deseasonalize: true` fits every model of a
  run to `Sigma_t / s_b(t)`, with the block-position factors `s_b` from
  the training sample, and multiplies its forecast of block `t` by
  `s_b(t)` before it is scored and stored. QLIKE is invariant to the
  rescaling. Nothing after the training sample enters the factors.
- **One recipe for every estimated model.** The filter, the fused
  filter, the Euclidean vech-GRU and SPD-SRU share the loss, the
  optimizer, the learning-rate schedule, the number of updates per epoch
  and the stopping rule; the vech-GRU receives the filter's exogenous
  inputs and is matched to it in parameter count.
- **Alignment.** Every forecaster returns `{h: (T, N, N)}` in which entry
  `t` is the forecast of block `t` issued at `t - h`; `tests/` checks,
  for every forecaster, that this forecast depends on nothing later than
  block `t - h`.
- **Combinations.** Weights are constants selected on the validation
  sample; the test sample is used for scoring only. The two-smoother
  benchmark Z of the paper is the best, on the validation sample, of the
  `EWMA(second rate)` and `diurnal EWMA(second rate)` combinations.
- **Confidence sets.** `mcs.csv` contains every series. `mcs_paper.csv`
  leaves out the GROUSE tracker fitted to the deseasonalized covariance,
  whose few near-singular forecasts prevent its elimination
  (`scripts/paper_mcs.py`).

## Notes on the stored results

- **Epoch limit of the runs `original`.** These runs used a limit of 80
  epochs. The filter stops before it in every seed; the two estimated
  benchmarks reach it. `cap300_*` re-estimates the benchmarks under the
  limit of 300 used by the seasonal runs; SPD-SRU was not re-estimated on
  Panel B.
- **Provenance of weights.** The filter of the runs `original` and the
  fused filter of the runs `fc_original` were estimated in August 2026
  and are evaluated with the corrected horizon alignment; their training
  histories are stored with them.
- **Names at run time.** `config_snapshot.json` and the JSON files under
  `combinations/` record the paths in use when a run was made. The
  directories were renamed on 21 November 2026:

  | now | at run time |
  |---|---|
  | `results/panelA/…` | `results/…` (Panel A had no directory of its own) |
  | `original` | `main_v5` (weights of the filter from `main_v2`; Panel B: `main`) |
  | `cap300_vech`, `cap300_spdsru` | `control_long`, `spdsru_long` |
  | `fc_original` | `ngf2/results/fc_main_v5` (Panel B: `fc_panelB_v5`) |
  | `fc_seasonal`, `fc_frozen_seasonal` | the same names under `ngf2/results/` |
  | `panelX/combinations` | `panelX/seasonal/combinations` |
  | store key `rcov` | `subsampled` |
  | `fc_seed*.pth`, `fc_training.csv`, `fc_qlike_*` | `v2_seed*.pth`, `v2_training.csv`, `v2_qlike_*` |

  The stores were rewritten without the two realized-covariance
  estimators that the paper does not use; the arrays that remain are
  unchanged.
- **Earlier versions.** The readouts, ablations, rank sweeps, banded
  corrections and the first evaluation protocol of earlier manuscripts
  are in the git history before version 3.0.0.
