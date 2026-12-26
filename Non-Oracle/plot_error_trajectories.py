"""Error of the leading candidate against the iteration, for every run of the
theoretical surface-catalysed case. One panel per algorithm, the measurement
noise drawn as a floor and the iteration at which the oracle accepted the model
marked on each curve.

    python plot_error_trajectories.py                 # inside regime
    python plot_error_trajectories.py --regime outside50
"""
import argparse, csv, collections
import numpy as np
import matplotlib.pyplot as plt

CSV = "r2_results.csv"
NOISE = 0.0982          # mean over the species, from the validation files
BUDGET = 12
COLOUR = {"ADoK-S": "#8c8c8c", "DASyR-LLM": "#1f4e79"}


def number(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--regime", default="inside",
                   choices=["inside", "border", "outside", "outside50"])
    p.add_argument("--csv", default=CSV)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    runs = collections.defaultdict(dict)
    oracle, algorithm = {}, {}
    for r in csv.DictReader(open(args.csv)):
        run, it = int(r["run"]), int(r["iteration"])
        runs[run][it] = r
        oracle[run] = number(r["converged_at_iteration"])
        algorithm[run] = r["algorithm"]

    col = f"rmse_{args.regime}"

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharex=True, sharey=True)
    for j, alg in enumerate(["ADoK-S", "DASyR-LLM"]):
        if True:
            ax = axes[j]
            ax.axhspan(0, NOISE, color="0.9", zorder=0)
            ax.axhline(NOISE, color="0.45", lw=0.8, ls="--", zorder=1)
            for run in sorted(r for r in runs if algorithm[r] == alg):
                its = sorted(runs[run])
                y = [number(runs[run][k][col]) for k in its]
                converged = not np.isnan(oracle[run])
                ax.plot(its, y, lw=0.9, alpha=0.75 if converged else 0.9,
                        ls="-" if converged else ":",
                        color=COLOUR[alg], zorder=2)
                if converged:                       # mark the oracle iteration
                    k = int(oracle[run])
                    if k in runs[run]:
                        ax.plot([k], [number(runs[run][k][col])], "o", ms=3.4,
                                color=COLOUR[alg], zorder=3)
            ax.set_yscale("log")
            ax.set_xlim(1, BUDGET)
            ax.set_xticks(range(2, BUDGET + 1, 2))
            ax.set_title(alg, fontsize=10)
            if j == 0:
                ax.set_ylabel("RMSE on the validation set", fontsize=9)
            ax.set_xlabel("Iteration", fontsize=9)
            ax.tick_params(labelsize=8)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)

    # one legend for the whole figure, so identity is never colour alone
    handles = [plt.Line2D([], [], color="0.3", lw=0.9, ls="-", label="converged"),
               plt.Line2D([], [], color="0.3", lw=0.9, ls=":", label="did not converge"),
               plt.Line2D([], [], color="0.3", marker="o", ls="none", ms=3.4,
                          label="iteration accepted by the oracle"),
               plt.Line2D([], [], color="0.45", lw=0.8, ls="--",
                          label="measurement noise")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               fontsize=8, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    out = args.out or f"error_trajectories_{args.regime}.pdf"
    fig.savefig(out, bbox_inches="tight")
    print("written", out)


if __name__ == "__main__":
    main()
