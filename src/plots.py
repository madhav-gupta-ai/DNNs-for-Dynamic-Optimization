"""Plotting helpers for control and state profiles.

Styling (serif/Times New Roman, high-DPI) matches the figures in the paper. The
functions take plain NumPy arrays (as returned by :func:`src.evaluate.evaluate`) so
they can be reused from the notebooks or the inference CLI.
"""

import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams["font.family"] = "serif"
rcParams["font.serif"] = ["Times New Roman", "Times", "DejaVu Serif"]


def plot_u_profile(t, u_pred, guess_u=None, control_label="u(t)", title=None, save_path=None):
    """Plot the predicted control profile (and, optionally, the pretrain guess)."""
    plt.figure(figsize=(7.5, 5), dpi=400)
    if guess_u is not None:
        plt.plot(t, guess_u, "b--", label=f"Guess {control_label}", linewidth=1.5)
    plt.plot(t, u_pred, "r-", label=f"Predicted {control_label}", linewidth=1.5)
    plt.xlabel("Time (t)", fontsize=12)
    plt.ylabel(f"Control {control_label}", fontsize=12)
    plt.title(title or f"Guess vs Predicted {control_label} Profile", fontsize=12)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.grid(True, linestyle="--", linewidth=0.5)
    plt.legend(fontsize=12, frameon=True)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=400, bbox_inches="tight")
    return plt.gcf()


def plot_state_profiles(t, x_profiles, save_path=None):
    """Plot each state variable x_i(t) on its own axes."""
    n = len(x_profiles)
    fig, axes = plt.subplots(n, 1, figsize=(8, 3 * n), dpi=200, squeeze=False)
    for i, x in enumerate(x_profiles):
        ax = axes[i][0]
        ax.plot(t, x, "b-", linewidth=1.5)
        ax.set_xlabel("Time (t)")
        ax.set_ylabel(f"x{i + 1}(t)")
        ax.grid(True, linestyle="--", linewidth=0.5)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig
