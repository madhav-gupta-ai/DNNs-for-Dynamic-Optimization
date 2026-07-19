"""The control-profile network.

A fully connected feedforward network that maps the independent variable ``t`` to
the control ``u(t)``. Identical in structure to the ``PINN`` class in the paper's
notebooks; the bounds and architecture are passed as arguments instead of read from
module globals so the same class serves every case study.
"""

import torch.nn as nn


class PINN(nn.Module):
    def __init__(self, num_hidden_layers, num_neurons, u_lower, u_upper):
        super().__init__()
        self.u_lower = u_lower
        self.u_upper = u_upper

        layers = [nn.Linear(1, num_neurons), nn.Tanh()]
        for _ in range(num_hidden_layers):
            layers.append(nn.Linear(num_neurons, num_neurons))
            layers.append(nn.Tanh())
        layers.append(nn.Linear(num_neurons, 1))
        layers.append(nn.Sigmoid())
        self.model = nn.Sequential(*layers)

    def forward(self, t):
        # Sigmoid output in [0, 1] rescaled to the control bounds [u_lower, u_upper].
        return self.u_lower + self.model(t) * (self.u_upper - self.u_lower)


def build_model(case, device):
    """Instantiate the network for ``case`` on ``device``."""
    return PINN(
        num_hidden_layers=case.num_hidden_layers,
        num_neurons=case.num_neurons,
        u_lower=case.u_lower,
        u_upper=case.u_upper,
    ).to(device)
