# ngf — Neural Geodesic Filter for realized covariance

Code, frozen results stores, and estimated checkpoints for

> Nag, R. and Choudhury, S. (2026). **Beating exponential smoothing
> with a learned factor-subspace filter: rank-truncation loss and
> forecast combination for realized covariance.** Under review at
> *Studies in Nonlinear Dynamics & Econometrics*.

Every number in every table of the paper and its online appendix is
produced by the pipelines in this repository from the frozen stores in
`results/` and `ngf2/results/`. Nothing is typed by hand. License: MIT.
Cite via `CITATION.cff`.

## What the paper does, in code terms

The paper has three stages. Each stage was frozen before the next was
run (Section 6.3 of the paper).

| Stage | Paper | Package | What it estimates |
|---|---|---|---|
| 1 | Sections 3, 7.3, 7.6–7.7 | `ngf/` | The Neural Geodesic Filter (NGF): a recurrent filter on Gr(N,k) × R^k × R^N, trained end-to-end on QLIKE, against EWMA, Ledoit–Wolf, DCC-GARCH, DCC-NL, HAR-DRD, GROUSE, PETRELS, SPD-SRU, a geodesic random walk, and a parameter-matched vech-GRU. |
| 2 | Sections 4, 7.3–7.4 | `ngf/` + `ngf2/diagnostics.py` | The rank-truncation benchmark: the oracle truncation loss F_k and the compressed reference Π_k(EWMA). It attributes the NGF–EWMA gap to the rank-k observation family and screens candidate remedies before any is estimated. |
| 3 | Sections 5, 7.1–7.2, 7.5–7.8 | `ngf2/` | Forecast combination of the filter with a full-covariance smoother (NGF-FC), the sector-banded correction (NGF-BR), their composition, placebo combinations, a second loss function, the Engle–Colacito test, and the rank sweep of the combination. |

### Terminology: paper versus code

The code predates the final wording of the paper. The identifiers in
the code were kept so that the frozen configurations and results
stores stay byte-identical to the runs. The map is

| Paper | Code |
|---|---|
| rank-truncation benchmark | representation floor, `repr_floor` |
| oracle truncation loss F_k | oracle floor |
| rank-truncation loss ℓ_tr | compression tax, family tax, `family_tax` |
| forecast combination with a full-covariance smoother (NGF-FC) | cone fusion, `ConeFusionFilter`, variant `fc` |
| smoother | anchor, `anchors.py` |
| combination weight β | gate, `beta` |
| forgetting rate γ | `gamma` |
| sector-banded correction (NGF-BR) | banded residual correction, variant `br` |
| Stage 1 / Stage 3 | v1 / Phase 2 (v2) |
| pre-specified | pre-registered |
| benchmarks | baselines |

## Layout

```
ngf/                    Stage-1 package
  geometry.py           Grassmann Log/Exp/dist/Procrustes; SPD LE and AI metrics
  state.py              Σ(s) reconstruction (PD by construction), Π_k, QLIKE
  model.py              NGF: GRU dynamics, horizontal heads, gain network, filter
  data.py               minute panel -> per-block RCOV store; audit; events; features
  baselines.py          EWMA, DCC-GARCH, DCC-NL, HAR-DRD, Ledoit-Wolf, geodesic RW,
                        GROUSE, PETRELS, SPD-SRU, parameter-matched vech-GRU
  evaluation.py         QLIKE series, DM (Newey-West), MCS (block bootstrap), GMV,
                        CUSUM and projection-residual readouts
  train.py              sequence training, splits, full-series forecasting
  synthetic.py          planted Gr(8,2) validation (the Stage-1 gate)
scripts/                Stage-1 drivers (see "Reproduction order")
configs/                frozen Stage-1 configurations (ablations, Panel B)
tests/                  Stage-1 unit tests
events/registry.yaml    hand-labelled stress-event registry (readouts)
results/                FROZEN Stage-1 stores: rcov_store.npz, main_v2, main_v3,
                        ablation_*, panelB/, diagnostics/, synthetic/
ngf2/                   Stage-3 package and drivers (own pyproject; imports ngf)
  ngf2/anchors.py       full-covariance smoother (linear | log space)
  ngf2/fusion.py        NGF-FC: factored prior + smoother + combination weight
  ngf2/banded.py        band / sector masks, residual smoother, Gershgorin PD safeguard
  ngf2/diagnostics.py   rank-truncation loss of candidate families (screening)
  ngf2/train.py         Stage-1 recipe verbatim; joint or frozen-backbone estimation
  ngf2/scripts/         Stage-3 drivers (see "Reproduction order")
  ngf2/configs/         frozen Stage-3 configurations (Panels A and B; joint,
                        frozen, frozen at k = 2, 4, 5, 6; BR; FC+BR)
  ngf2/tests/           nesting propositions, PD guarantees, masks, smoke test
  ngf2/results/         FROZEN Stage-3 stores: fc_main, fc_frozen, fc_frozen_k*,
                        br_main, fcbr_main, panelB, family_tax, fixed_beta,
                        mcs_full, placebo, extra_losses, rank_curve
```

The manuscript, its figures, and the table fragments it `\input`s live
in a local `paper/` directory that is not part of the repository. The
drivers below write the fragments there (`paper/table_*.tex`).

## Data

Raw NSE one-minute bars were obtained under a commercial data license
and cannot be redistributed. Everything derived from them is here:

* `results/rcov_store.npz` — Panel A (15 large caps, 2015–2026,
  T = 13,685 blocks of 75 minutes): per-block realized covariance under
  three estimators, block returns, exogenous features.
* `results/panelB/rcov_store.npz` — the same for Panel B (15 mid caps).
* `results/main_v2/ngf_seed*.pth`, `results/ablation_*/ngf_seed*.pth`,
  `results/panelB/**/ngf_seed*.pth` — Stage-1 checkpoints.
* `ngf2/results/*/v2_seed*.pth` — Stage-3 checkpoints.
* `qlike_*_h{1,5}.csv` in every results directory — the per-block loss
  series behind every DM test and confidence set.

Readers who hold a license for NSE minute bars can rebuild the stores
with `scripts/build_rcov.py` from `data/{SYMBOL}_minute.csv` files
(columns `date, open, high, low, close, volume`).

## Install

```bash
pip install -e .[dev]          # Stage-1 package `ngf`
cd ngf2 && pip install -e .[dev] && cd ..   # Stage-3 package `ngf2`
```

Python ≥ 3.10, PyTorch ≥ 2.0. No GPU is required for any step.

## Reproduction order

Every command below is deterministic given the frozen stores. The
table fragment that each step writes is named with the table or
appendix section of the paper that it fills.

### Stage 1 (repository root)

```bash
pytest
python scripts/run_synthetic.py                       # gate; must pass first
python scripts/build_rcov.py                          # skip if results/rcov_store.npz is present
python scripts/run_experiments.py --tag main_v2       # NGF (5 seeds) + pre-specified benchmarks
python scripts/run_experiments.py --tag main_v3 --reuse-ngf main_v2
                                                      # + DCC-NL, GROUSE, PETRELS, SPD-SRU on the
                                                      #   frozen NGF forecasts          -> Table 1
python scripts/run_ablations.py                       # k = 2,4,5,6; fixed gain; kernel target
python scripts/compute_repr_floor.py --tag main_v3    # F_k and Π_k(EWMA)        -> Table 6
python scripts/tracker_readout.py --tag main_v3 --method petrels
python scripts/tracker_readout.py --tag main_v3 --method grouse
python scripts/readout_inference.py --tag main_v3     # AUC bootstrap CIs      -> appendix
python scripts/sensitivity.py --tag main_v3           # MCS block lengths, DM ranges
python scripts/check_level_bias.py --tag main_v2      # Jensen check           -> appendix
python scripts/benchmark_complexity.py                # cost table             -> appendix
python scripts/make_tables.py --tag main_v3           # table_main, table_h5, table_floor,
                                                      # table_ablations, table_gmv,
                                                      # table_sdm, table_sseeds, ...
```

`main_v2` and `main_v3` share the same five NGF checkpoints. `main_v3`
adds the post-hoc benchmarks (DCC-NL, GROUSE, PETRELS, SPD-SRU) scored
against the frozen Stage-1 NGF forecasts. The frozen-backbone recipe of
Stage 3 reads its backbone from `results/main_v2`.

### Panel B (repository root)

```bash
python scripts/build_rcov.py --config configs/panel_b.yaml
python scripts/run_experiments.py --config configs/panel_b.yaml --tag main
python scripts/compute_repr_floor.py --config configs/panel_b.yaml --tag main
for K in 2 4 5 6; do
  python scripts/run_experiments.py --config configs/panel_b_k$K.yaml \
      --tag k$K --skip-dcc --skip-trackers --skip-spdsru --skip-vech
done
python scripts/panelb_rank_repair.py                  # -> results/panelB/diagnostics/rank_repair.csv
python scripts/make_tables.py --tag main_v3           # also emits table_panelb, table_panelb_ranks
```

`k = 2` was selected post hoc on Panel B by this sweep. The paper says
so. Every Panel-A result keeps the pre-specified `k = 3`.

### Stage 3 (from `ngf2/`)

```bash
cd ngf2
pytest
python scripts/run_synthetic.py                       # gate; must pass first
python scripts/compute_family_tax.py                  # screening             -> Table 7
# the four pre-specified estimators and the Panel-B replication
python scripts/run_experiments.py --config configs/panel_a_fc.yaml        --tag fc_main   --reuse-v1-losses ../results/main_v3
python scripts/run_experiments.py --config configs/panel_a_fc_frozen.yaml --tag fc_frozen --reuse-v1-losses ../results/main_v3
python scripts/run_experiments.py --config configs/panel_a_br.yaml        --tag br_main   --reuse-v1-losses ../results/main_v3
python scripts/run_experiments.py --config configs/panel_a_fcbr.yaml      --tag fcbr_main --reuse-v1-losses ../results/main_v3
python scripts/run_experiments.py --config configs/panel_b_fc.yaml        --tag fc_panelB
python scripts/export_beta_paths.py --config configs/panel_a_fc.yaml --tag fc_main
python scripts/make_tables.py --out ../paper          # table_v2_main, _dm, _seeds, _gmv,
                                                      # _beta, _readouts, _tax, _taxfull
# analyses added for the SNDE version
python scripts/fixed_beta_control.py                  # constant-weight control  (Section 7.5)
python scripts/mcs_full.py                            # MCS vs all 14 benchmarks -> Table 2, appendix
python scripts/placebo_combinations.py --with-spdsru  # placebo combinations     -> Table 9, Fig. 13
python scripts/extra_losses.py --with-spdsru          # Engle-Colacito -> Table 4; Frobenius -> appendix
for K in 2 4 5 6; do                                  # rank sweep of the frozen combination
  python scripts/run_experiments.py --config configs/panel_a_fc_frozen_k$K.yaml \
      --tag fc_frozen_k$K --reuse-v1-losses ../results/main_v3
done
python scripts/rank_curve.py                          # -> table_v2_rankcurve (Fig. 9, appendix)
```

The frozen-at-`k` configurations read their backbones from
`../results/ablation_k{K}`. `extra_losses.py --tables-only` rewrites
the two fragments from saved series without recomputing forecasts.

## Pre-specification and staging

Each results directory holds a `config_snapshot.json` written at run
time. The Stage-1 NGF checkpoints (`results/main_v2`) were frozen
before any Stage-3 estimation; the Stage-3 drivers consume the Stage-1
loss series read-only (`--reuse-v1-losses`) so that every Stage-1
number in a Stage-3 table is byte-identical to the Stage-1 run. The
Stage-3 success criterion and failure conditions were written down in
`ngf2/README.md` before the first Stage-3 estimation and that section
is unchanged. The git history keeps the dated commits of both stages:
`ngf2/` was developed as a nested repository and is merged here as a
subtree with its commits intact.

## Honest caveats

* The arccos in the principal angles is clamped with a dtype-aware
  epsilon; Exp and Log use a safe-where small-step branch. All geometry
  runs in float64.
* F_k is measured, not assumed: Π_k is the greedy top-k
  eigendecomposition, not the family-optimal projection, and F_k is not
  monotone in k on factor-free matrices. The tests document this.
* `run_experiments.py` writes `gmv.csv` from the last trained seed.
  The Engle–Colacito test in `extra_losses.py` uses seed-mean
  forecasts. The paper states both conventions (Section 7.2).
* DCC and DCC-NL are the slowest benchmarks; `--skip-dcc` omits them
  while iterating. At N = 15 the nonlinear-shrinkage correction to the
  correlation target is negligible, as the paper reports.
* The SPD-SRU rows of the placebo and Engle–Colacito tables come from a
  re-estimation under the shared recipe (`--with-spdsru`), not from the
  Stage-1 results store; the re-estimated test QLIKE reproduces the
  Stage-1 value (12.797 at h = 1, 11.790 at h = 5).
