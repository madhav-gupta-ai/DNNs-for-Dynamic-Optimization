"""DNN + Runge-Kutta dynamic optimization of chemical processes.

Shared modules for the four case studies in the paper. See ``config.CASES`` for the
per-case definitions and the notebooks in ``notebooks/`` for worked examples.
"""

from . import config, dynamics, evaluate, model, plots, rk4, train

__all__ = ["config", "dynamics", "evaluate", "model", "plots", "rk4", "train"]
