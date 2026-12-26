"""
R² comparison with an independent y-axis for each case study.
Keep this file next to plot_results.py (it reuses its style and data loading).

Usage:
    python plot_r2_independent.py --csv_dir ./csv2 --output r2_comparison_independent.pdf
"""

import argparse

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns

from plot_results import (ALG_COLORS, ALG_ORDER, ALG_XLABELS, CASE_LABELS, CASES,
                          FIG_GRID, load_metrics, load_results)


def fig_r2_independent(metrics_df, results_df):
    avg_iter = results_df.groupby(["case_study", "algorithm"])["iterations"].mean()

    fig, axes = plt.subplots(2, 3, figsize=FIG_GRID, sharey=False)
    fig.suptitle("Predictive Performance (R²)", fontsize=11, fontweight="bold", y=0.985)

    for ax, case in zip(axes.flatten(), CASES):
        sub = metrics_df[metrics_df["case_study"] == case]
        sns.boxplot(
            data=sub, x="algorithm", y="R2",
            hue="algorithm", hue_order=ALG_ORDER, order=ALG_ORDER, palette=ALG_COLORS,
            width=0.5, fliersize=0, ax=ax, legend=False, linewidth=0.8,
        )
        sns.stripplot(
            data=sub, x="algorithm", y="R2", order=ALG_ORDER, color="black",
            size=2.5, alpha=0.6, jitter=True, ax=ax,
        )

        # Each axis fits its own data, with the same relative margins in every panel
        lo, hi = sub["R2"].min(), sub["R2"].max()
        ax.set_ylim(lo - 0.08 * (hi - lo), hi + 0.20 * (hi - lo))
        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.3f"))

        # Mean number of iterations, at the same height in every panel
        for i, alg in enumerate(ALG_ORDER):
            ax.text(i, 0.97, f"{avg_iter[case, alg]:.1f} iter.",
                    transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=7.5, color="dimgray", zorder=10,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1))

        ax.set_title(CASE_LABELS[case], fontsize=9)
        ax.set_xlabel("")
        ax.set_ylabel("R²" if ax.get_subplotspec().is_first_col() else "")
        ax.set_xticks(range(len(ALG_ORDER)))
        ax.set_xticklabels(ALG_XLABELS, fontsize=9)
        ax.tick_params(axis="y", labelsize=8)

    fig.tight_layout()
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_dir", default="./csv2")
    parser.add_argument("--output", default="r2_comparison_independent.pdf")
    args = parser.parse_args()

    fig = fig_r2_independent(load_metrics(args.csv_dir), load_results(args.csv_dir))
    fig.savefig(args.output, bbox_inches="tight", dpi=600)
    print(f"Saved: {args.output}")
