"""ngf2 — Phase 2 of the NGF program: paying less of the compression tax.

The representation-floor diagnostic of the v1 paper (Nag & Choudhury,
"The Representation Floor") attributed the NGF-EWMA gap to the QLIKE
cost of the rank-k-plus-diagonal observation family itself, not to the
learned dynamics. This package implements the two prescriptions that
diagnosis makes:

  1. Full-cone measurement fusion (`ngf2.fusion.ConeFusionFilter`):
     the factored Grassmann state becomes a *prior* rather than a
     constraint — the forecast is a gated combination, in the SPD cone,
     of the factored prediction and a trained full-cone smoothing
     anchor. The forecaster family nests both NGF (beta -> 0) and the
     RiskMetrics EWMA (beta -> 1, linear anchor at gamma = 1 - lambda).

  2. Banded off-diagonal residual correction (`ngf2.banded`):
     the family Sigma(s) + tau*E with E supported on a band or
     sector-block mask, positive definite by a Gershgorin damping
     argument (Prop. 2 of the v2 paper).

Depends on the v1 `ngf` package (installed from the parent repository)
for geometry, state, baselines, training utilities, and evaluation.
"""

__version__ = "0.1.0"
