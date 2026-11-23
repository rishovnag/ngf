"""Display names for models whose results-store key differs from the
name used in the paper.

The stores, loss-series file names and forecast dictionaries key the
Cholesky-factor heterogeneous autoregression as "HAR-DRD", the name in
use when they were written. That name belongs to a different model (the
variance-correlation decomposition of Oh and Patton, used by Bollerslev,
Patton and Quaedvlieg), so every table and figure shows "Cholesky-HAR".
Keys are left unchanged so that existing stores stay readable.
"""
from __future__ import annotations

DISPLAY = {"HAR-DRD": "Cholesky-HAR"}


def display(name: str) -> str:
    """Map a key of the stores (possibly inside a longer label, such as
    "HAR-DRD (seasonal)") to the name shown in tables and figures."""
    for key, shown in DISPLAY.items():
        name = name.replace(key, shown)
    return name
