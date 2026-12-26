"""Initial conditions of the validation experiments against the training domain.

Reads the four validation files and plots the initial condition of every
validation experiment in the plane of the first two species.

    python plot_validation_domain.py --out Figures/validation_domain.pdf
    python plot_validation_domain.py --domain 5 --species 0 1
"""
import argparse
import numpy as np
import matplotlib.pyplot as plt

FILES = [("validation_inside.npz",    "Interior",                     "o", "#1f6fb4"),
         ("validation_border.npz",    "Boundary, within 5%",        "s", "#6a4c93"),
         ("validation_outside.npz",   "Moderate extrap., \u2264 20%", "^", "#e8740c"),
         ("validation_outside50.npz", "Aggressive extrap., \u2264 50%", "D", "#c0392b")]
BANDS = [(1.20, "#e8740c", "+20%", (0, (6, 4))),
         (1.50, "#c0392b", "+50%", (0, (2, 3)))]
FS = 13


def initial_conditions(path, ix, iy):
    """One point per experiment: the concentrations at the first time point."""
    d = np.load(path)
    keys = sorted((k for k in d.files if k.startswith("exp_")),
                  key=lambda k: int(k.split("_")[1]))
    return np.array([[d[k][ix, 0], d[k][iy, 0]] for k in keys])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--domain", type=float, default=10.0, help="upper bound of the training domain")
    p.add_argument("--lower", type=float, default=0.0, help="lower bound of the training domain")
    p.add_argument("--species", type=int, nargs=2, default=[0, 1], help="rows to plot, x then y")
    p.add_argument("--names", nargs=2, default=["C_{A,0}", "C_{B,0}"])
    p.add_argument("--initial", type=float, nargs="+", default=[2.0, 0.0, 10.0, 1.0],
                   help="initial experiments as x1 y1 x2 y2 ...")
    p.add_argument("--layout", choices=["column", "wide"], default="column",
                   help="column: fits one journal column, legend below; wide: legend at the side")
    p.add_argument("--out", default="validation_domain.pdf")
    args = p.parse_args()
    ix, iy = args.species
    lo, hi = args.lower, args.domain

    column = args.layout == "column"
    global FS
    FS = 8 if column else 13
    fig, ax = plt.subplots(figsize=(3.35, 4.15) if column else (7.2, 6.0))

    # training domain and the two extrapolation bands
    ax.add_patch(plt.Rectangle((lo, lo), hi - lo, hi - lo, facecolor="#eaeff6",
                               edgecolor="black", lw=1.6, zorder=1))
    for factor, colour, label, dash in BANDS:
        top = lo + (hi - lo) * factor
        ax.add_patch(plt.Rectangle((lo, lo), top - lo, top - lo, facecolor=colour,
                                   edgecolor=colour, lw=1.3, ls=dash, alpha=0.06, zorder=0))
        ax.text(top, top + (hi - lo) * 0.012, label, color=colour, fontsize=FS - 1,
                ha="right", va="bottom")
    ax.text(lo + (hi - lo) * 0.04, hi - (hi - lo) * 0.05,
            "Training domain" if column else "Training domain\n(where MBDoE may design)",
            fontsize=FS - 1, fontweight="bold", va="top", zorder=7,
            bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1.0))

    for path, label, marker, colour in FILES:
        pts = initial_conditions(path, ix, iy)
        ax.plot(pts[:, 0], pts[:, 1], marker, ms=4.5 if column else 7, mfc=colour,
                mec="white", mew=0.5 if column else 0.7, ls="none", zorder=5,
                label=label if column else f"{label} ({len(pts)})")

    c0 = np.array(args.initial, float).reshape(-1, 2)
    ax.plot(c0[:, 0], c0[:, 1], "o", ms=8 if column else 12, mfc="#ffd400", mec="black",
            mew=1.1 if column else 1.4, ls="none", zorder=6,
            label="Initial experiments $\\mathbf{C}_0$")

    ax.set_xlabel(f"${args.names[0]}$ (M)", fontsize=FS)
    ax.set_ylabel(f"${args.names[1]}$ (M)", fontsize=FS)
    ax.tick_params(labelsize=FS - 1)
    span = (hi - lo) * 1.5
    ax.set_xlim(lo - span * 0.03, lo + span * 1.03)
    ax.set_ylim(lo - span * 0.03, lo + span * 1.03)
    ax.set_aspect("equal")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if column:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False,
                  fontsize=FS - 1, handletextpad=0.3, columnspacing=1.0, labelspacing=0.45,
                  borderpad=0.0)
    else:
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False, fontsize=FS - 1,
                  handletextpad=0.4, labelspacing=0.8)

    fig.savefig(args.out, bbox_inches="tight")
    print("written", args.out)


if __name__ == "__main__":
    main()