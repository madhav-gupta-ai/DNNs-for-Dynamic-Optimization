"""Runge-Kutta 4th-order integration of the state ODEs.

``rk4_step`` and the rollout loop are taken verbatim from the paper's notebooks.
The network predicts ``u(t)`` on the time grid; the state trajectory is obtained by
stepping the ODEs from the initial conditions with the control held at each grid point.
"""

import torch


def rk4_step(x, u, h, derivatives):
    x = torch.stack(x)
    k1 = derivatives(x, u)
    k2 = derivatives(x + (h / 2) * k1, u)
    k3 = derivatives(x + (h / 2) * k2, u)
    k4 = derivatives(x + h * k3, u)
    return x + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)


def rollout(model, t_tensor, initial_conditions, h, derivatives, device, track_grad=True):
    """Integrate the state trajectory for the control predicted by ``model``.

    Returns ``(u_pred, x_profiles)`` where ``x_profiles`` is a list of 1-D tensors,
    one per state variable, over the time grid. During training ``track_grad=True`` so
    gradients flow from the objective through the rollout into the network weights;
    for evaluation ``track_grad=False`` detaches the graph for speed.
    """
    u_pred = model(t_tensor)
    if not track_grad:
        u_pred = u_pred.detach()

    x_profiles = [[torch.tensor([val], dtype=torch.float32, device=device)]
                  for val in initial_conditions]

    for i in range(len(t_tensor) - 1):
        current_state = [x[-1] for x in x_profiles]
        x_next = rk4_step(current_state, u_pred[i], h, derivatives)
        for j, x in enumerate(x_next):
            x_profiles[j].append(x)

    x_profiles = [torch.stack(profile).squeeze() for profile in x_profiles]
    return u_pred, x_profiles
