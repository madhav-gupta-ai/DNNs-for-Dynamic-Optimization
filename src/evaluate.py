"""Evaluate a trained control network on a dense time grid.

Reproduces the paper's reported objective, which is measured on ``TEST_POINTS`` (5000)
time points. Returns the objective, the constraint loss (constrained cases), the
predicted control profile, and the integrated state trajectories.
"""

import numpy as np
import torch

from . import config
from .dynamics import DERIVATIVES, OBJECTIVES, PENALTIES
from .model import build_model
from .rk4 import rollout


def load_model(case, model_path, device=config.DEVICE):
    """Build the case network and load saved weights (state_dict)."""
    model = build_model(case, device)
    state = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def evaluate(case, model, num_points=config.TEST_POINTS, device=config.DEVICE):
    """Return ``(objective, constraint_loss, t, u_pred, x_profiles)`` on a dense grid."""
    t_values = np.linspace(case.t0, case.tf, num_points)
    t_tensor = torch.tensor(t_values, dtype=torch.float32, device=device).view(-1, 1)
    h = (case.tf - case.t0) / num_points

    with torch.no_grad():
        u_pred, x_profiles = rollout(model, t_tensor, case.initial_conditions, h,
                                     DERIVATIVES[case.num], device, track_grad=False)
        objective = OBJECTIVES[case.num](x_profiles).item()
        constraint_loss = (PENALTIES[case.num](x_profiles, num_points).item()
                           if case.constraints_exist else 0.0)

    return objective, constraint_loss, t_values, u_pred.cpu().numpy().flatten(), \
        [p.cpu().numpy() for p in x_profiles]


def summary(case, objective, constraint_loss):
    """One-line comparison of the achieved objective against the published value."""
    err = abs(objective - case.target) / abs(case.target) * 100
    line = (f"Case {case.num} ({case.title}): objective = {objective:.8g}  "
            f"(paper {case.target:g}, diff {err:.4f}%)")
    if case.constraints_exist:
        line += f"  constraint_loss = {constraint_loss:.3e}"
    return line
