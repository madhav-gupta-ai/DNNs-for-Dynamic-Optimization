"""Per-case problem definitions and training constants.

All values are taken verbatim from the paper's four case-study notebooks
(hyperparameters correspond to Table 2 of the manuscript). Nothing here changes
the underlying formulation; the module simply gathers the constants that the
original notebooks kept as globals so that ``src`` and the notebooks can share them.
"""

from dataclasses import dataclass

import torch

# Reproducibility. The original notebooks set no seed; we fix one so fresh runs
# are repeatable. Set before building/using a model (see ``seed_everything``).
SEED = 0

# Optional CUDA. Defaults to CPU (the environment the paper ran on), so behaviour
# is unchanged on a machine without a GPU.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Grid resolution and schedule (paper Table 1).
TRAIN_POINTS = 500          # time points used during training
TEST_POINTS = 5000          # time points used for the final reported objective
PRETRAIN_EPOCHS = 1000
INITTRAIN_EPOCHS = 10       # constrained cases only
RETRAIN_EPOCHS = 1000
PRETRAIN_INITTRAIN_LR = 1e-4  # fixed learning rate for the constraint pre-fit


@dataclass
class Case:
    num: int
    name: str
    title: str
    t0: float
    tf: float
    u_lower: float
    u_upper: float
    guess_u_t0: float          # value of the linear guess profile at t0
    guess_u_tf: float          # value of the linear guess profile at tf
    initial_conditions: list   # x(t0)
    num_hidden_layers: int
    num_neurons: int
    pretrain_lr: float
    retrain_lr: float
    constraints_exist: bool
    penalty_weight_base: float
    penalty_inc_epoch: int
    target: float              # published objective (paper Table 3)


CASES = {
    1: Case(
        num=1,
        name="case1",
        title="Batch Reactor Consecutive Reaction (A->B->C)",
        t0=0.0, tf=1.0,
        u_lower=298.0, u_upper=398.0,
        guess_u_t0=398.0, guess_u_tf=298.0,
        initial_conditions=[1.0, 0.0],
        num_hidden_layers=4, num_neurons=78,
        pretrain_lr=6.36e-3, retrain_lr=8.88e-4,
        constraints_exist=False,
        penalty_weight_base=0.0, penalty_inc_epoch=1,
        target=0.61078357,
    ),
    2: Case(
        num=2,
        name="case2",
        title="Tubular Reactor Parallel Reaction (A->B, B->C)",
        t0=0.0, tf=1.0,
        u_lower=0.0, u_upper=5.0,
        guess_u_t0=0.0, guess_u_tf=5.0,
        initial_conditions=[1.0, 0.0],
        num_hidden_layers=4, num_neurons=80,
        pretrain_lr=9.08e-3, retrain_lr=2.24e-4,
        constraints_exist=False,
        penalty_weight_base=0.0, penalty_inc_epoch=1,
        target=0.57331943,
    ),
    3: Case(
        num=3,
        name="case3",
        title="Plug Flow Reactor Catalyst Blend (A<->B->C)",
        t0=0.0, tf=12.0,
        u_lower=0.0, u_upper=1.0,
        guess_u_t0=1.0, guess_u_tf=0.0,
        initial_conditions=[1.0, 0.0],
        num_hidden_layers=3, num_neurons=98,
        pretrain_lr=9.90e-3, retrain_lr=2.15e-4,
        constraints_exist=False,
        penalty_weight_base=0.0, penalty_inc_epoch=1,
        target=0.47658845,
    ),
    4: Case(
        num=4,
        name="case4",
        title="Ethanol Production (fed-batch fermentation)",
        t0=0.0, tf=54.0,
        u_lower=0.0, u_upper=12.0,
        guess_u_t0=0.0, guess_u_tf=12.0,
        initial_conditions=[1.0, 150.0, 0.0, 10.0],
        num_hidden_layers=2, num_neurons=72,
        pretrain_lr=5.64e-3, retrain_lr=1.58e-4,
        constraints_exist=True,
        penalty_weight_base=3464109.569, penalty_inc_epoch=164,
        target=20430.672,
    ),
}


def seed_everything(seed: int = SEED) -> None:
    """Seed Python/NumPy/torch RNGs for repeatable runs."""
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
