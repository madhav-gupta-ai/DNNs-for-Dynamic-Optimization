"""Training pipeline: pretrain to a guess profile, then optimize the objective.

Mirrors the paper's notebooks: (1) pretrain the network to a linear guess ``u(t)``
profile (MSE); (2) for constrained cases, a short pre-fit that reduces the constraint
violation; (3) retrain to maximize the objective, with a linearly ramped penalty on any
constraint violation. The loss is ``-objective + penalty_weight * constraint_loss``.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from . import config
from .dynamics import DERIVATIVES, OBJECTIVES, PENALTIES
from .rk4 import rollout


def make_grids(case, num_points, device):
    """Time grid, linear guess-profile tensor, and step size for ``case``."""
    t_values = np.linspace(case.t0, case.tf, num_points)
    guess_u_values = np.linspace(case.guess_u_t0, case.guess_u_tf, num_points)
    t_tensor = torch.tensor(t_values, dtype=torch.float32, device=device).view(-1, 1)
    guess_u_tensor = torch.tensor(guess_u_values, dtype=torch.float32, device=device).view(-1, 1)
    h = (case.tf - case.t0) / num_points
    return t_tensor, guess_u_tensor, h


def loss_function(case, model, t_tensor, h, epoch, num_points, device):
    """Objective loss (plus ramped constraint penalty for constrained cases)."""
    u_pred, x_profiles = rollout(model, t_tensor, case.initial_conditions, h,
                                 DERIVATIVES[case.num], device, track_grad=True)
    objective = OBJECTIVES[case.num](x_profiles)

    if case.constraints_exist:
        constraint_loss = PENALTIES[case.num](x_profiles, num_points)
        if epoch > case.penalty_inc_epoch:
            penalty_weight = case.penalty_weight_base
        else:
            penalty_weight = case.penalty_weight_base * (epoch / case.penalty_inc_epoch)
        loss = -objective + penalty_weight * constraint_loss
    else:
        constraint_loss = torch.tensor(0.0, device=device)
        loss = -objective

    return loss, objective, constraint_loss


def pretrain(model, t_tensor, guess_u_tensor, epochs, lr, verbose=True):
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    for epoch in range(epochs):
        optimizer.zero_grad()
        u_pred = model(t_tensor)
        loss = criterion(u_pred, guess_u_tensor)
        loss.backward()
        optimizer.step()
        if verbose and (epoch + 1) % 100 == 0:
            print(f"[pretrain] epoch {epoch + 1}/{epochs}  loss {loss.item():.6f}")
    return model


def inittrain(case, model, t_tensor, h, epochs, lr, num_points, device, verbose=True):
    """Reduce the constraint violation before objective optimization (constrained cases)."""
    optimizer = optim.Adam(model.parameters(), lr=lr)
    for epoch in range(epochs):
        optimizer.zero_grad()
        _, x_profiles = rollout(model, t_tensor, case.initial_conditions, h,
                                DERIVATIVES[case.num], device, track_grad=True)
        loss = PENALTIES[case.num](x_profiles, num_points)
        loss.backward()
        optimizer.step()
        if verbose:
            print(f"[inittrain] epoch {epoch + 1}/{epochs}  constraint {loss.item():.6f}")
    return model


def retrain(case, model, t_tensor, h, epochs, lr, num_points, device, verbose=True):
    optimizer = optim.Adam(model.parameters(), lr=lr)
    for epoch in range(epochs):
        optimizer.zero_grad()
        loss, objective, constraint_loss = loss_function(
            case, model, t_tensor, h, epoch, num_points, device)
        if torch.isnan(loss):
            print("[retrain] loss is nan, stopping")
            break
        loss.backward()
        optimizer.step()
        if verbose and (epoch + 1) % 100 == 0:
            print(f"[retrain] epoch {epoch + 1}/{epochs}  objective {objective.item():.6f}  "
                  f"constraint {constraint_loss.item():.6f}")
    return model


def train_case(case, num_points=config.TRAIN_POINTS, device=config.DEVICE, verbose=True):
    """Full pipeline for one case; returns the trained model."""
    from .model import build_model

    config.seed_everything()
    model = build_model(case, device)
    t_tensor, guess_u_tensor, h = make_grids(case, num_points, device)

    pretrain(model, t_tensor, guess_u_tensor, config.PRETRAIN_EPOCHS, case.pretrain_lr, verbose)
    if case.constraints_exist:
        inittrain(case, model, t_tensor, h, config.INITTRAIN_EPOCHS,
                  config.PRETRAIN_INITTRAIN_LR, num_points, device, verbose)
    retrain(case, model, t_tensor, h, config.RETRAIN_EPOCHS, case.retrain_lr,
            num_points, device, verbose)
    return model
