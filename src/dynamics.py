"""Per-case ODE systems, objectives, and constraint penalties.

The derivative and objective expressions are copied verbatim from the paper's four
case-study notebooks (``case1.ipynb`` ... ``case4.ipynb``). ``x`` is the stacked state
vector, ``u`` the control value at the current time point, and ``x_profiles`` the list
of full state trajectories (each a 1-D tensor over the time grid).
"""

import torch


# --- Case 1: batch reactor, A -> B -> C; maximize x2(tf) ---------------------
def derivatives_case1(x, u):
    x1, x2 = x
    dx1 = -4000 * torch.exp(-2500 / u) * x1 ** 2
    dx2 = (4000 * torch.exp(-2500 / u) * x1 ** 2) - (620000 * torch.exp(-5000 / u) * x2)
    return torch.stack([dx1, dx2])


def objective_case1(x_profiles):
    return torch.clamp(x_profiles[2 - 1][-1], min=0)


# --- Case 2: tubular reactor, A -> B, B -> C; maximize x2(tf) -----------------
def derivatives_case2(x, u):
    x1, x2 = x
    dx1 = -(u + 0.5 * u ** 2) * x1
    dx2 = u * x1
    return torch.stack([dx1, dx2])


def objective_case2(x_profiles):
    return torch.clamp(x_profiles[2 - 1][-1], min=0)


# --- Case 3: plug flow reactor catalyst blend; maximize 1 - x1(zf) - x2(zf) ---
def derivatives_case3(x, u):
    x1, x2 = x
    dx1 = u * (10 * x2 - x1)
    dx2 = -u * (10 * x2 - x1) - (1 - u) * x2
    return torch.stack([dx1, dx2])


def objective_case3(x_profiles):
    return torch.clamp(1 - x_profiles[1 - 1][-1] - x_profiles[2 - 1][-1], min=0)


# --- Case 4: fed-batch ethanol fermentation; maximize x3(tf) * x4(tf) ---------
def derivatives_case4(x, u):
    x1, x2, x3, x4 = x
    g1 = (0.408 / (1 + x3 / 16)) * (x2 / (0.22 + x2))
    g2 = (1 / (1 + x3 / 71.5)) * (x2 / (0.44 + x2))
    dx1 = g1 * x1 - u * (x1 / x4)
    dx2 = -10 * g1 * x1 + u * ((150 - x2) / x4)
    dx3 = g2 * x1 - u * (x3 / x4)
    dx4 = u
    return torch.stack([dx1, dx2, dx3, dx4])


def objective_case4(x_profiles):
    return torch.clamp(x_profiles[3 - 1][-1] * x_profiles[4 - 1][-1], min=1)


def penalty_case4(x_profiles, num_points):
    # Mean relative violation of the reactor-volume bound 0 <= x4 <= 200.
    x4_profile = x_profiles[4 - 1]
    constraint_loss = torch.clamp(x4_profile - 200, min=0).sum() + torch.clamp(-x4_profile, min=0).sum()
    return constraint_loss / (num_points * 200)


DERIVATIVES = {
    1: derivatives_case1,
    2: derivatives_case2,
    3: derivatives_case3,
    4: derivatives_case4,
}

OBJECTIVES = {
    1: objective_case1,
    2: objective_case2,
    3: objective_case3,
    4: objective_case4,
}

PENALTIES = {
    4: penalty_case4,
}
