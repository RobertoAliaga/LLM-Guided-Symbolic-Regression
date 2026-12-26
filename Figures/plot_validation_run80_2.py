"""
Predictions of the Run 80 model (DASyR-LLM, bacterial protein production) on four
validation experiments, with 95% confidence and prediction bands.

Usage: python plot_validation_run80.py --data_dir validation
Needs validation_inside.npz, validation_border.npz, validation_outside.npz and
validation_outside50.npz in data_dir.
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from scipy.integrate import solve_ivp
from scipy.stats import t as student_t

# ── what to plot: (file, experiment number, panel title) ─────────────────────
PANELS = [
    ("validation_inside",    14, "Interior"),
    ("validation_border",    29, "Boundary"),
    ("validation_outside",    9, "Moderate extrapolation"),
    ("validation_outside50", 12, "Aggressive extrapolation"),
]

# ── model of Run 80: r = k1*B*(S - k2) / ((B + k3)*(S + k4)) ─────────────────
THETA = np.array([3.5070, -0.0245, 7.0316, 2.0125])
STOICH = np.array([1.0, -0.2, 0.4])          # dB/dt = r, dS/dt = -0.2 r, dP/dt = 0.4 r
TIME = np.linspace(0, 15, 30)
SIGMA = 0.1                                  # measurement noise

# Initial conditions of the experiments used to fit Run 80 (they set the band width)
TRAIN_ICS = [
    [1.0, 8.0, 1.0],     # initial experiment 1
    [0.5, 10.0, 0.0],    # initial experiment 2
    [2.0, 20.0, 5.0],                  # MBDoE experiment 1
    [0.1, 5.68667756, 2.83686979],     # MBDoE experiment 2
]

SPECIES = ["Biomass", "Substrate", "Product"]
COLORS = ["salmon", "royalblue", "darkviolet"]


def simulate(theta, ic):
    k1, k2, k3, k4 = theta

    def rhs(_, c):
        b, s, _p = c
        return STOICH * k1 * b * (s - k2) / ((b + k3) * (s + k4))

    return solve_ivp(rhs, (TIME[0], TIME[-1]), ic, t_eval=TIME,
                     method="LSODA", rtol=1e-9, atol=1e-11).y


def jacobian(ic):
    """d(concentrations)/d(theta) by central differences; shape (species, times, params)."""
    columns = []
    for j, value in enumerate(THETA):
        h = 1e-4 * abs(value)
        up, down = THETA.copy(), THETA.copy()
        up[j] += h
        down[j] -= h
        columns.append((simulate(up, ic) - simulate(down, ic)) / (2 * h))
    return np.stack(columns, axis=-1)


def parameter_covariance():
    """Linearised covariance from the training experiments (not from the validation data)."""
    J = np.concatenate([jacobian(ic).reshape(-1, len(THETA)) for ic in TRAIN_ICS])
    dof = J.shape[0] - J.shape[1]
    return SIGMA**2 * np.linalg.inv(J.T @ J), student_t.ppf(0.975, dof)


def predict(ic, cov, t_value):
    """Mean prediction and half-widths of the 95% confidence and prediction bands."""
    J = jacobian(ic)
    var = np.einsum("stj,jk,stk->st", J, cov, J)
    return simulate(THETA, ic), t_value * np.sqrt(var), t_value * np.sqrt(var + SIGMA**2)


def print_summary(data, cov, t_value):
    """Error and band coverage over all the validation experiments."""
    print(f"{'dataset':24s} RMSE   % of points inside the prediction band")
    for name, d in data.items():
        err, inside = [], []
        for i in range(1, sum(k.startswith("exp_") for k in d.files) + 1):
            mean, _, pi = predict(d[f"ic_val_ic_{i}"], cov, t_value)
            e = d[f"exp_{i}"] - mean
            err.append(e)
            inside.append(np.abs(e) <= pi)
        print(f"{name:24s} {np.sqrt(np.mean(np.square(err))):.3f}  {100 * np.mean(inside):.1f}")


def main(data_dir, output):
    data = {name: np.load(os.path.join(data_dir, name + ".npz")) for name, _, _ in PANELS}
    cov, t_value = parameter_covariance()
    print_summary(data, cov, t_value)

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.4), sharex=True)
    for ax, (name, i, title), letter in zip(axes.flat, PANELS, "abcd"):
        observed, ic = data[name][f"exp_{i}"], data[name][f"ic_val_ic_{i}"]
        mean, ci, pi = predict(ic, cov, t_value)
        for j, color in enumerate(COLORS):
            ax.fill_between(TIME, np.clip(mean[j] - pi[j], 0, None), mean[j] + pi[j],
                            color=color, alpha=0.18, linewidth=0, zorder=2)
            ax.fill_between(TIME, np.clip(mean[j] - ci[j], 0, None), mean[j] + ci[j],
                            color=color, alpha=0.35, linewidth=0, zorder=3)
            ax.plot(TIME, mean[j], color=color, linewidth=1.8, zorder=4)
            ax.plot(TIME, observed[j], "o", markersize=3.8, markerfacecolor="white",
                    markeredgecolor=color, markeredgewidth=1.0, zorder=5)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=7)
        ax.text(-0.11, 1.045, f"{letter})", transform=ax.transAxes, fontsize=11, fontweight="bold")
        ax.set_xlim(-0.4, 15.4)
        ax.set_xticks(range(0, 16, 5))
        ax.set_ylim(0, 1.04 * max((mean + pi).max(), observed.max()))
        ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
        ax.grid(color="0.9", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("0.4")
        ax.tick_params(labelsize=9, color="0.4", length=3)
    # zoom on the first hours of biomass in panel (d), where the scale hides the noise
    name, i, _ = PANELS[3]
    observed, (mean, ci, pi) = data[name][f"exp_{i}"][0], predict(data[name][f"ic_val_ic_{i}"], cov, t_value)
    zoom = axes[1, 1].inset_axes([0.08, 0.24, 0.40, 0.31])
    early = TIME <= 6.3
    x, y, c = TIME[early], mean[0][early], COLORS[0]
    zoom.fill_between(x, np.clip(y - pi[0][early], 0, None), y + pi[0][early], color=c, alpha=0.18, linewidth=0)
    zoom.fill_between(x, np.clip(y - ci[0][early], 0, None), y + ci[0][early], color=c, alpha=0.35, linewidth=0)
    zoom.plot(x, y, color=c, linewidth=1.6)
    zoom.plot(x, observed[early], "o", markersize=3.4, markerfacecolor="white",
              markeredgecolor=c, markeredgewidth=0.9)
    zoom.set_xlim(-0.3, 6.5)
    zoom.set_ylim(0, 1.8)
    zoom.set_xticks([0, 3, 6])
    zoom.set_yticks([0, 1])
    zoom.tick_params(labelsize=7.5, color="0.4", length=2, pad=2)
    zoom.grid(color="0.92", linewidth=0.6)
    zoom.set_axisbelow(True)
    zoom.spines[:].set_color("0.6")
    zoom.text(0.05, 0.93, "Biomass (zoom)", transform=zoom.transAxes, fontsize=7.5, va="top")

    for ax in axes[1]:
        ax.set_xlabel("Time (h)", fontsize=10)
    for ax in axes[:, 0]:
        ax.set_ylabel("Concentration (–)", fontsize=10)

    handles = [Line2D([], [], color=c, linewidth=2.2, label=s) for s, c in zip(SPECIES, COLORS)]
    handles += [Line2D([], [], marker="o", linestyle="None", markerfacecolor="white",
                       markeredgecolor="0.35", markersize=4.5, label="Validation data"),
                Patch(color="0.35", alpha=0.47, linewidth=0, label="95% confidence band"),
                Patch(color="0.35", alpha=0.18, linewidth=0, label="95% prediction band")]
    fig.align_ylabels(axes[:, 0])
    fig.tight_layout(rect=(0, 0.075, 1, 1), h_pad=1.4, w_pad=1.8)
    fig.legend(handles=handles, ncol=3, fontsize=9, frameon=False,
               loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.savefig(output, bbox_inches="tight", dpi=600)
    print(f"Saved: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validation plot for Run 80")
    parser.add_argument("--data_dir", default="./validation", help="Folder with the .npz files")
    parser.add_argument("--output", default="fig_validation_run80.pdf", help="Output path")
    args = parser.parse_args()
    main(args.data_dir, args.output)
