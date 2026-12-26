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

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.3), sharex=True, sharey=True)
    for ax, sigma, letter in zip(axes, NOISE_LEVELS, "abc"):
        # 0.1 is the actual validation data; higher levels are simulated
        if sigma == 0.1:
            observed = data[f"exp_{EXPERIMENT}"]
        else:
            observed = np.clip(clean + rng.normal(0, sigma, clean.shape), 0, None)
        pi = np.sqrt(ci**2 + (t_value * sigma) ** 2)
        print(f"sigma = {sigma}: {100 * np.mean(np.abs(observed - mean) <= pi):.1f}% inside the prediction band")

        for j, color in enumerate(COLORS):
            ax.fill_between(TIME, np.clip(mean[j] - pi[j], 0, None), mean[j] + pi[j],
                            color=color, alpha=0.18, linewidth=0, zorder=2)
            ax.fill_between(TIME, np.clip(mean[j] - ci[j], 0, None), mean[j] + ci[j],
                            color=color, alpha=0.35, linewidth=0, zorder=3)
            ax.plot(TIME, mean[j], color=color, linewidth=1.8, zorder=4)
            ax.plot(TIME, observed[j], "o", markersize=3.4, markerfacecolor="white",
                    markeredgecolor=color, markeredgewidth=0.9, zorder=5)
        ax.set_title(rf"$\sigma = {sigma}$", fontsize=11, pad=7)
        ax.text(-0.08, 1.05, letter, transform=ax.transAxes, fontsize=11, fontweight="bold")
        ax.set_xlim(-0.5, 15.5)
        ax.set_xticks(range(0, 16, 5))
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
        ax.set_xlabel("Time (h)", fontsize=10)
        ax.grid(color="0.9", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("0.4")
        ax.tick_params(labelsize=9, color="0.4", length=3)
    axes[0].set_ylabel("Concentration (–)", fontsize=10)

    handles = [Line2D([], [], color=c, linewidth=2.2, label=s) for s, c in zip(SPECIES, COLORS)]
    handles += [Line2D([], [], marker="o", linestyle="None", markerfacecolor="white",
                       markeredgecolor="0.35", markersize=4.5, label="Noisy data"),
                Patch(color="0.35", alpha=0.47, linewidth=0, label="95% confidence band"),
                Patch(color="0.35", alpha=0.18, linewidth=0, label="95% prediction band")]
    fig.tight_layout(rect=(0, 0.14, 1, 1), w_pad=1.0)
    fig.legend(handles=handles, ncol=3, fontsize=9, frameon=False,
               loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.savefig(output, bbox_inches="tight", dpi=600)
    print(f"Saved: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Effect of measurement noise, Run 80")
    parser.add_argument("--data_dir", default="./validation", help="Folder with the .npz files")
    parser.add_argument("--output", default="fig_noise_run80.pdf", help="Output path")
    args = parser.parse_args()
    main(args.data_dir, args.output)
