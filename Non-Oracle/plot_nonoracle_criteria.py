"""One figure with every candidate stopping signal against the iteration, for
all runs of the theoretical surface-catalysed case: one row per signal, one
column per algorithm. Runs that recovered the ground truth are drawn as solid
lines with the iteration of convergence marked; runs that did not are dotted.

    python plot_nonoracle_criteria.py
    python plot_nonoracle_criteria.py --signals rmse_inside mbdoe_diff mbdoe_vs_previous
    python plot_nonoracle_criteria.py --out figure.pdf
"""
import argparse, csv, collections
import numpy as np
import matplotlib.pyplot as plt

CSV = "criteria_results.csv"
NOISE = 0.0982                 # mean over the species, from the validation files
BUDGET = 12
# same convention as the other figures of the manuscript
COLOUR = {"ADoK-S": "#c0392b", "DASyR-LLM": "#1f4e79"}
# Most permissive threshold that never stops a run before the ground truth is
# recognised. Obtained with hindsight from the whole set of runs, so it is an
# upper bound on what any rule could achieve, not a criterion a practitioner
# could set in advance. From stopping_rules_summary.csv; None draws no line.
CRITERION = {"rmse_inside": 0.09949, "mbdoe_diff": 0.1127,
             "mbdoe_vs_previous": 0.1186}
DEFAULT = ["rmse_inside", "mbdoe_diff", "mbdoe_vs_previous"]
LABEL = {
    "rmse_inside":       "Validation RMSE",
    "rmse_border":       "Validation RMSE, boundary",
    "rmse_outside":      "Validation RMSE, moderate",
    "rmse_outside50":    "Validation RMSE, aggressive",
    "r2_inside":         "Validation $R^2$",
    "mbdoe_diff":        "Model discrepancy,\nleading pair",
    "mbdoe_vs_previous": "Model discrepancy,\nconsecutive leaders",
}
PANEL = "abcdefghij"


def number(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--signals", nargs="+", default=DEFAULT)
    p.add_argument("--csv", default=CSV)
    p.add_argument("--out", default="nonoracle_criteria.pdf")
    args = p.parse_args()

    runs = collections.defaultdict(dict)
    oracle, algorithm = {}, {}
    for r in csv.DictReader(open(args.csv)):
        runs[int(r["run"])][int(r["iteration"])] = r
        oracle[int(r["run"])] = number(r["converged_at_iteration"])
        algorithm[int(r["run"])] = r["algorithm"]

    algs = ["ADoK-S", "DASyR-LLM"]
    nrow = len(args.signals)
    fig, axes = plt.subplots(nrow, 2, figsize=(7.2, 1.95 * nrow + 0.7),
                             sharex=True, squeeze=False)

    for i, col in enumerate(args.signals):
        rmse = col.startswith("rmse")
        r2 = col.startswith("r2")
        # one vertical scale per signal, so the two algorithms are comparable
        for j, alg in enumerate(algs):
            ax = axes[i][j]
            thr = CRITERION.get(col)
            if thr is not None:
                ax.axhspan(ax.get_ylim()[0] if False else 0, thr,
                           color="0.92", zorder=0)
                ax.axhline(thr, color="0.35", lw=1.0, ls="--", zorder=1)
            for run in sorted(r for r in runs if algorithm[r] == alg):
                its = sorted(runs[run])
                y = [number(runs[run][k][col]) for k in its]
                ok = not np.isnan(oracle[run])
                ax.plot(its, y, lw=0.9, alpha=0.8, ls="-" if ok else ":",
                        color=COLOUR[alg], zorder=2)
                if ok and int(oracle[run]) in runs[run]:
                    k = int(oracle[run])
                    ax.plot([k], [number(runs[run][k][col])], "o", ms=6,
                            color=COLOUR[alg], mec="white", mew=1.1, zorder=4)
            if not r2:
                ax.set_yscale("log")
            else:
                ax.set_ylim(-0.1, 1.02)
            ax.set_xlim(1, BUDGET)
            ax.set_xticks(range(2, BUDGET + 1, 2))
            ax.tick_params(labelsize=8)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.text(0.02, 0.06, f"({PANEL[2 * i + j]})", transform=ax.transAxes,
                    fontsize=9, fontweight="bold")
            if i == 0:
                ax.set_title(alg, fontsize=10)
            if i == nrow - 1:
                ax.set_xlabel("Iteration", fontsize=9)
            if j == 0:
                ax.set_ylabel(LABEL.get(col, col), fontsize=9)
        lo = min(axes[i][j].get_ylim()[0] for j in (0, 1))
        hi = max(axes[i][j].get_ylim()[1] for j in (0, 1))
        for j in (0, 1):
            axes[i][j].set_ylim(lo, hi)
        axes[i][1].tick_params(labelleft=False)

    handles = [plt.Line2D([], [], color="0.3", lw=0.9, ls="-",
                          label="recovered the ground truth"),
               plt.Line2D([], [], color="0.3", lw=0.9, ls=":",
                          label="did not recover it"),
               plt.Line2D([], [], color="0.3", marker="o", ls="none", ms=6,
                          mec="white", mew=1.1,
                          label="iteration of convergence"),
               plt.Line2D([], [], color="0.35", lw=1.0, ls="--",
                          label="best threshold without premature stops")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.035 + 0.004 * nrow, 1, 1))
    fig.savefig(args.out, bbox_inches="tight")
    print("written", args.out)


if __name__ == "__main__":
    main()