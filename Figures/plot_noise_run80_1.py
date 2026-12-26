"""
Run 80 model against the same validation experiment with increasing measurement noise.
Illustrative: only the 0.1 level corresponds to the noise used in the study; the other
two are generated here by adding noise to the noise-free validation trajectory.

Usage: python plot_noise_run80.py --data_dir validation
Needs plot_validation_run80.py in the same folder.
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from plot_validation_run80 import COLORS, SPECIES, TIME, parameter_covariance, predict

DATASET, EXPERIMENT = "validation_inside", 14
NOISE_LEVELS = [0.1, 0.3, 0.5]
SEED = 42


def main(data_dir, output):
    data = np.load(os.path.join(data_dir, DATASET + ".npz"))
    clean = data[f"no_noise_exp_{EXPERIMENT}"]
    cov, t_value = parameter_covariance()
    mean, ci, _ = predict(data[f"ic_val_ic_{EXPERIMENT}"], cov, t_value)
    rng = np.random.default_rng(SEED)

    # one row per species (shared scale, so the noise levels can be compared)
    fig, axes = plt.subplots(3, len(NOISE_LEVELS), figsize=(7.2, 6.2), sharex=True, sharey="row")
    for col, sigma in enumerate(NOISE_LEVELS):
        # 0.1 is the actual validation data; higher levels are simulated
        if sigma == 0.1:
            observed = data[f"exp_{EXPERIMENT}"]
        else:
            observed = np.clip(clean + rng.normal(0, sigma, clean.shape), 0, None)
        pi = np.sqrt(ci**2 + (t_value * sigma) ** 2)
        print(f"sigma = {sigma}: {100 * np.mean(np.abs(observed - mean) <= pi):.1f}% inside the prediction band")

        for row, (species, color) in enumerate(zip(SPECIES, COLORS)):
            ax = axes[row, col]
            ax.fill_between(TIME, np.clip(mean[row] - pi[row], 0, None), mean[row] + pi[row],
                            color=color, alpha=0.18, linewidth=0, zorder=2)
            ax.fill_between(TIME, np.clip(mean[row] - ci[row], 0, None), mean[row] + ci[row],
                            color=color, alpha=0.40, linewidth=0, zorder=3)
            ax.plot(TIME, mean[row], color=color, linewidth=1.8, zorder=4)
            ax.plot(TIME, observed[row], "o", markersize=3.6, markerfacecolor="white",
                    markeredgecolor=color, markeredgewidth=1.0, zorder=5)
            ax.set_xlim(-0.5, 15.5)
            ax.set_xticks(range(0, 16, 5))
            ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
            ax.grid(color="0.9", linewidth=0.7)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("0.4")
            ax.tick_params(labelsize=9, color="0.4", length=3)
            if row == 0:
                ax.set_title(rf"$\sigma = {sigma}$", fontsize=11, pad=8)
            if row == 2:
                ax.set_xlabel("Time (h)", fontsize=10)
            if col == 0:
                ax.set_ylabel(species, fontsize=10.5)
    for ax in axes[:, 0]:
        ax.set_ylim(bottom=0)

    handles = [Line2D([], [], marker="o", linestyle="None", markerfacecolor="white",
                      markeredgecolor="0.35", markersize=4.5, label="Noisy data"),
               Line2D([], [], color="0.35", linewidth=1.8, label="Model prediction"),
               Patch(color="0.35", alpha=0.50, linewidth=0, label="95% confidence band"),
               Patch(color="0.35", alpha=0.18, linewidth=0, label="95% prediction band")]
    fig.align_ylabels(axes[:, 0])
    fig.tight_layout(rect=(0, 0.045, 1, 1), h_pad=1.0, w_pad=1.0)
    fig.legend(handles=handles, ncol=4, fontsize=8.5, frameon=False,
               loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.savefig(output, bbox_inches="tight", dpi=600)
    print(f"Saved: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Effect of measurement noise, Run 80")
    parser.add_argument("--data_dir", default="./validation", help="Folder with the .npz files")
    parser.add_argument("--output", default="fig_noise_run80.pdf", help="Output path")
    args = parser.parse_args()
    main(args.data_dir, args.output)
