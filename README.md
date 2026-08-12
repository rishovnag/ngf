# The Representation Floor — diagnosing and closing the compression tax

Code for **"The Representation Floor: Diagnosing and Closing the
Compression Tax in Factored Manifold Filters for Realized Covariance"**
(Nag & Choudhury). Every number in every table of the paper and its
supplement is produced by these pipelines from frozen results stores;
nothing is typed by hand. License: MIT. Cite via `CITATION.cff`.

The paper is one complete working cycle of a measured diagnostic:

- **Attribute** — the *representation floor* compresses a reference
  forecaster's output through a manifold filter's own observation map
  Π_k and prices family membership directly. Applied to the **Neural
  Geodesic Filter (NGF)** — a recurrent state-space model on
  Gr(N,k) × ℝᵏ × ℝᴺ with a learned tangent-space transition and a
  learned geodesic gain, PD by construction, trained end-to-end on
  QLIKE — it attributes the filter's entire gap to a RiskMetrics EWMA
  (+0.85 of 0.88 QLIKE) to the rank-k-plus-diagonal family itself.
- **Price** — the same construction prices candidate remedies before
  training them: banded enrichments recover at most a third of the tax
  (the PD damping refuses the rest); the full cone is free.
- **Treat** — the **Cone-Fusion Filter (NGF-FC)** keeps the factored
  state as a prior and gates it against a trained full-cone anchor;
  the family provably nests both NGF (gate→0) and EWMA (gate→1,
  γ=1−λ), unit-tested at 1e−12.
- **Verify** — under the frozen protocol, NGF-FC beats EWMA at both
  horizons on two panels with Model Confidence Set dominance, ties
  uncompressed SPD-SRU at the daily horizon, and (in its frozen-
  backbone form, where the readout cannot degrade by construction)
  costs nothing in stress-readout quality (AUC 0.780).

## Layout

```
ngf/          Stage 1 (diagnose): geometry, factored state, NGF filter,
              baselines (EWMA, DCC/DCC-NL, HAR-DRD, LW, GROUSE,
              PETRELS, SPD-SRU, vech-GRU), evaluation (DM/MCS/GMV/
              readouts), training
scripts/      Stage-1 pipelines: build_rcov, run_synthetic (CI gate),
              run_experiments, run_ablations, compute_repr_floor,
              readout + sensitivity + complexity diagnostics,
              make_tables
configs/      frozen Stage-1 configurations (ablations, Panel B)
events/       hand-labeled stress-event registry (editable; metrics
              recompute from it)
tests/        Exp∘Log=id, gauge invariance, PD-by-construction, QLIKE
              properties, DM/MCS sanity, planted-dynamics recovery
ngf2/         Stage 2 (price + treat): cone anchor, fusion filter,
              banded family with Gershgorin PD guarantee, family-tax
              pricing, headroom pricer; its own scripts/, configs/,
              tests/ (nesting identities, PD under adversarial
              corrections, end-to-end smoke)
```

## Install

```bash
pip install -e .            # stage-1 package (ngf)
pip install -e ngf2/[dev]   # stage-2 package (ngf2; depends on ngf)
pytest tests/ ngf2/tests/
```

## Reproduction order

Data note: raw NSE minute bars are license-restricted and not
redistributed. The frozen results stores (`rcov_store.npz` per panel)
and all seed checkpoints are published as Release assets so every
table reproduces without the raw data (place them under `results/`).

```bash
# Stage 1 — diagnose
python scripts/run_synthetic.py               # CI gate
python scripts/run_experiments.py --tag main  # NGF + all baselines
python scripts/run_ablations.py
python scripts/compute_repr_floor.py --tag main
python scripts/sensitivity.py --tag main
python scripts/make_tables.py --tag main

# Stage 2 — price, treat, verify (from ngf2/)
cd ngf2
python scripts/run_synthetic.py               # gate: tax ordering +
                                              #   machine-precision nesting
python scripts/compute_family_tax.py          # the prescription, priced
python scripts/run_experiments.py --config configs/panel_a_fc.yaml \
    --tag fc_main --reuse-v1-losses ../results/main_v3
#   ... likewise br_main / fcbr_main / fc_frozen / panel_b_fc
python scripts/export_beta_paths.py --config configs/panel_a_fc.yaml --tag fc_main
python scripts/fixed_beta_control.py          # gate-free fixed-blend control
python scripts/price_headroom.py              # post-hoc combination ceiling
python scripts/make_tables.py --out ../paper
```

## Sequential pre-registration

The evaluation ran in frozen stages, each committed before the next:
the Stage-1 criterion (failed at its MCS half — reported); the
diagnosis; the Stage-2 designs, pricing decision rules, criterion (the
Stage-1 MCS criterion verbatim, against EWMA), and three falsifiers —
frozen, with the results section drafted on generated placeholder
tables, before the first treatment run. One falsifier fired (joint
training erodes the readout; the frozen-backbone recipe, whose
readout cannot degrade by construction, sidesteps it at no forecast
cost) and is reported. The git history of this repository and its
predecessors timestamps the sequence.
