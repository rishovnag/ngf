"""ngf: forecasting the realized covariance of intraday blocks.

The factor-subspace filter (ngf.model), its fusion with a smoother
(ngf.fusion), the benchmark forecasters (ngf.baselines), the data
pipeline and the intraday level factor (ngf.data), and the evaluation
tools (ngf.evaluation).
"""
from .config import DEFAULT_CONFIG, load_config, save_config_snapshot

__all__ = ["DEFAULT_CONFIG", "load_config", "save_config_snapshot"]
__version__ = "3.0.0"
