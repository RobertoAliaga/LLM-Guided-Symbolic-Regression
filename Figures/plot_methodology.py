"""
SR Pipeline Figure — Two-Stage Symbolic Regression Workflow
=============================================================

Reads the raw output files produced by the ADoK-S / LLM-guided SR pipeline
for a single experiment and builds a three-panel schematic figure showing:

    (a) SR fit of the concentration trajectory, h(t) ~ C
    (b) Differentiation of h(t) to obtain estimated reaction rates, h_dot(t)
    (c) SR fit of the kinetic rate law, r_hat = m(C, theta_m) ~ h_dot(t)

Each panel's inset shows the real Pareto front (complexity vs. loss/AIC)
of the candidate models explored by PySRRegressor at that stage.

Expected input files (default names, all optional to override via CLI):
    synthetic_data_step1.npz               noisy + no-noise concentration data
    estimated_derivatives_Exp1.json        numdifftools-based derivative estimates
    optimized_concentration_models_Exp1.json   ranked concentration model candidates
    best_rate_models_all_experiments.json  ranked rate-law model candidates (all runs)
    hall_of_fame_conc.csv                  raw PySR Pareto front, concentration stage
    hall_of_fame_rate.csv                  raw PySR Pareto front, rate-law stage (optional)

Usage
-----
    python plot_methodology.py --data_dir ./data --output sr_pipeline.pdf

    # or override individual files:
    python plot_sr_pipeline_figure.py \\
        --npz synthetic_data_step1.npz \\
        --derivatives estimated_derivatives_Exp1.json \\
        --conc_models optimized_concentration_models_Exp1.json \\
        --rate_models best_rate_models_all_experiments.json \\
        --hof_conc hall_of_fame_conc.csv \\
        --hof_rate hall_of_fame_rate.csv \\
        --exp_key exp_1 --species_a A --species_b B \\
        --output sr_pipeline.pdf
"""

import os
import re
import json
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ── style ──────────────────────────────────────────────────────────────────

COLOR_A   = "#2A9D8F"
COLOR_B   = "#B08800" 
COLOR_FIT = "#7B3F9E"

plt.rcParams.update({
    "font.size": 11,
    "font.family": "Arial",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
})

# Restricted namespace used to safely evaluate PySR-style equation strings
_SAFE_NAMES = {
    "exp": np.exp, "log": np.log, "sqrt": np.sqrt,
    "sin": np.sin, "cos": np.cos, "tanh": np.tanh, "abs": np.abs,
    "np": np,
}


def eval_expr(equation, **variables):
    """Safely evaluate a PySR-style symbolic expression string."""
    env = dict(_SAFE_NAMES)
    env.update(variables)
    return eval(equation, {"__builtins__": {}}, env)


def prettify_equation(equation, decimals=3):
    """Round long decimal literals in a PySR-style equation string for
    cleaner on-plot display (does not affect the numerical evaluation)."""
    def _round(match):
        return f"{float(match.group()):.{decimals}g}"
    return re.sub(r"-?\d+\.\d+(?:e-?\d+)?", _round, equation)


# ── data loading ─────────────────────────────────────────────────────────────

def load_concentration_data(npz_path, exp_key):
    """Load noisy (and, if present, noise-free) concentration trajectories."""
    data = np.load(npz_path, allow_pickle=True)
    noisy = data[exp_key]
    no_noise_key = f"no_noise_{exp_key}"
    no_noise = data[no_noise_key] if no_noise_key in data.files else None
    return noisy, no_noise


def load_derivatives(json_path, species_a, species_b):
    with open(json_path) as f:
        d = json.load(f)
    t = np.array(d["Time"])
    dA = np.array(d[f"{species_a}_derivative"])
    dB = np.array(d[f"{species_b}_derivative"])
    return t, dA, dB


def load_best_concentration_model(json_path, species):
    """Return the equation string with the lowest AIC for a given species."""
    with open(json_path) as f:
        d = json.load(f)
    candidates = d[species]
    best = min(candidates, key=lambda m: m["aic"])
    return best["equation"], candidates


def load_best_rate_model(json_path):
    """Return (best_discovered_model, ground_truth_model) from a flat list of
    candidate rate models pooled across experiments/runs."""
    with open(json_path) as f:
        models = json.load(f)
    discovered = [m for m in models if not m.get("is_ground_truth", False)]
    ground_truth = [m for m in models if m.get("is_ground_truth", False)]
    best = min(discovered, key=lambda m: m["aic"]) if discovered else None
    gt = ground_truth[0] if ground_truth else None
    return best, gt


def load_pareto_front(csv_path):
    if csv_path is None or not os.path.exists(csv_path):
        return None
    return pd.read_csv(csv_path)


# ── plotting ───────────────────────────────────────────────────────────────

def add_pareto_inset(ax, hof_df, bbox, ylabel="Loss", log_y=True, title="Pareto front\n(AIC-selected)"):
    """Draw a small inset with the real complexity-vs-loss Pareto front,
    marking the lowest-loss (selected) candidate."""
    if hof_df is None:
        return
    inset = ax.inset_axes(bbox)
    inset.plot(hof_df["Complexity"], hof_df["Loss"], "o-", color="gray", ms=3, lw=1)
    best_idx = hof_df["Loss"].idxmin()
    inset.scatter(hof_df.loc[best_idx, "Complexity"], hof_df.loc[best_idx, "Loss"],
                  color=COLOR_FIT, marker="*", s=80, zorder=5)
    if log_y:
        inset.set_yscale("log")
    inset.set_xlabel("Complexity", fontsize=7, labelpad=1)
    inset.set_ylabel(ylabel, fontsize=7, labelpad=1)
    inset.tick_params(labelsize=6, length=2)
    inset.set_title(title, fontsize=6.5, pad=2)
    inset.grid(alpha=0.2)


def build_figure(
    t_data, A_data, B_data,
    t_deriv, A_deriv, B_deriv,
    hA_eq, hB_eq,
    rate_best_eq, rate_gt_eq,
    hof_conc_df, hof_rate_df,
    t_min=None, t_max=None, n_dense=300,
    show_pareto_insets=False,
):
    t_min = t_min if t_min is not None else float(t_data.min())
    t_max = t_max if t_max is not None else float(t_data.max())
    t_dense = np.linspace(t_min, t_max, n_dense)

    hA_dense = eval_expr(hA_eq, t=t_dense)
    hB_dense = eval_expr(hB_eq, t=t_dense)

    r_pred_dense = eval_expr(rate_best_eq, A=hA_dense, B=hB_dense) if rate_best_eq else None
    r_gt_dense = eval_expr(rate_gt_eq, A=hA_dense, B=hB_dense) if rate_gt_eq else None

    # Estimated rate from data: r = -dA/dt for A <=> B (adjust sign/stoichiometry as needed)
    r_est_points = -A_deriv

    fig = plt.figure(figsize=(13.5, 4.3))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1, 1, 1], wspace=0.55)

    # ---------- (a) concentration trajectory fit ----------
    axA = fig.add_subplot(gs[0])
    axA.scatter(t_data, A_data, s=18, color=COLOR_A, alpha=0.85, label=r"$C_A$ data", zorder=3)
    axA.plot(t_dense, hA_dense, color=COLOR_A, lw=2.2, zorder=2)
    axA.scatter(t_data, B_data, s=18, color=COLOR_B, alpha=0.85, label=r"$C_B$ data", zorder=3)
    axA.plot(t_dense, hB_dense, color=COLOR_B, lw=2.2, zorder=2)
    axA.set_xlabel("Time (h)")
    axA.set_ylabel("Concentration (M)")
    axA.set_title("(a) SR: concentration trajectory\n" + r"$\mathbf{h}(t^{(i)}) \approx \mathbf{C}^{(i)}$", fontsize=11)
    axA.legend(frameon=False, fontsize=9, loc="upper right")

    eq_box = dict(facecolor="white", edgecolor="none", alpha=0.75, pad=3)
    axA.text(0.97, 0.16, rf"$h_A(t) = {prettify_equation(hA_eq)}$",
              transform=axA.transAxes, ha="right", va="top",
              fontsize=7.5, color=COLOR_A, bbox=eq_box)
    axA.text(0.97, 0.06, rf"$h_B(t) = {prettify_equation(hB_eq)}$",
              transform=axA.transAxes, ha="right", va="top",
              fontsize=7.5, color=COLOR_B, bbox=eq_box)

    if show_pareto_insets:
        add_pareto_inset(axA, hof_conc_df, bbox=[0.53, 0.10, 0.44, 0.40])

    # ---------- (b) differentiation ----------
    axB = fig.add_subplot(gs[1])
    axB.plot(t_deriv, A_deriv, color=COLOR_A, lw=2.0, marker="o", ms=3, label=r"$\dot{h}_A(t)$")
    axB.plot(t_deriv, B_deriv, color=COLOR_B, lw=2.0, marker="o", ms=3, label=r"$\dot{h}_B(t)$")
    axB.axhline(0, color="gray", lw=0.6)
    axB.set_xlabel("Time (h)")
    axB.set_ylabel(r"$dC/dt$ (M/h)")
    axB.set_title("(b) Differentiation\n" + r"$\dot{\mathbf{h}}(t) = \dfrac{d\,\mathbf{h}(t)}{dt}$", fontsize=11)
    axB.legend(frameon=False, fontsize=9)

    # ---------- (c) kinetic rate law discovery ----------
    axC = fig.add_subplot(gs[2])
    axC.scatter(t_deriv, r_est_points, s=20, color=COLOR_A, alpha=0.85, zorder=3,
                label=r"estimated rate ($-\dot{h}_A$)")
    if r_pred_dense is not None:
        axC.plot(t_dense, r_pred_dense, color="black", lw=2, ls="--", zorder=2,
                 label="SR-discovered rate law")
    if r_gt_dense is not None:
        axC.plot(t_dense, r_gt_dense, color="gray", lw=1.5, ls=":", zorder=1,
                 label="ground-truth rate law")
    axC.set_xlabel("Time (h)")
    axC.set_ylabel(r"Rate, $\hat{r}$ (M/h)")
    axC.set_title("(c) SR: kinetic rate law\n" + r"$\hat{\mathbf{r}}(t) = m(\mathbf{C}(t),\boldsymbol{\theta}_m)$", fontsize=11)
    axC.legend(frameon=False, fontsize=8, loc="upper right")

    rate_eq_display = None
    if rate_best_eq:
        rate_eq_display = prettify_equation(rate_best_eq.replace("A", "C_A").replace("B", "C_B"))
    elif rate_gt_eq:
        rate_eq_display = prettify_equation(rate_gt_eq.replace("A", "C_A").replace("B", "C_B"))

    if rate_eq_display:
        axC.text(
            0.7, 0.5,
            rf"$\hat{{r}}(C_A, C_B) = {rate_eq_display}$",
            transform=axC.transAxes,
            ha="center", va="center",
            fontsize=7.5,
            color="black",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=3),
        )

    if show_pareto_insets:
        add_pareto_inset(axC, hof_rate_df, bbox=[0.50, 0.42, 0.46, 0.40])

    return fig


# ── main ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Build the two-stage SR pipeline figure from raw result files")
    parser.add_argument("--data_dir", default=".", help="Directory containing all input files (used as default prefix)")
    parser.add_argument("--npz", default="synthetic_data_step1.npz")
    parser.add_argument("--derivatives", default="estimated_derivatives_Exp1.json")
    parser.add_argument("--conc_models", default="optimized_concentration_models_Exp1.json")
    parser.add_argument("--rate_models", default="best_rate_models_all_experiments.json")
    parser.add_argument("--hof_conc", default="hall_of_fame_conc.csv",
                         help="Pareto front (Complexity,Loss,Equation) for the concentration SR stage")
    parser.add_argument("--hof_rate", default="hall_of_fame_rate.csv",
                         help="Pareto front (Complexity,Loss,Equation) for the rate-law SR stage (optional)")
    parser.add_argument("--exp_key", default="exp_1", help="Key of the experiment inside the .npz file")
    parser.add_argument("--species_a", default="A")
    parser.add_argument("--species_b", default="B")
    parser.add_argument("--output", default="sr_pipeline_figure.pdf")
    parser.add_argument("--show_pareto_insets", action="store_true",
                         help="Show small Pareto-front insets in panels (a) and (c). Off by default.")
    args = parser.parse_args()

    def resolve(path):
        return path if os.path.isabs(path) or os.path.exists(path) else os.path.join(args.data_dir, path)

    npz_path = resolve(args.npz)
    deriv_path = resolve(args.derivatives)
    conc_path = resolve(args.conc_models)
    rate_path = resolve(args.rate_models)
    hof_conc_path = resolve(args.hof_conc)
    hof_rate_path = resolve(args.hof_rate)

    print(f"Loading concentration data from: {npz_path} [{args.exp_key}]")
    noisy, _ = load_concentration_data(npz_path, args.exp_key)
    A_data, B_data = noisy[0], noisy[1]

    print(f"Loading derivative estimates from: {deriv_path}")
    t_deriv, A_deriv, B_deriv = load_derivatives(deriv_path, args.species_a, args.species_b)

    # assume the noisy data share the same time grid as the derivative file
    t_data = t_deriv

    print(f"Loading best concentration models from: {conc_path}")
    hA_eq, _ = load_best_concentration_model(conc_path, args.species_a)
    hB_eq, _ = load_best_concentration_model(conc_path, args.species_b)
    print(f"  h_{args.species_a}(t) = {hA_eq}")
    print(f"  h_{args.species_b}(t) = {hB_eq}")

    print(f"Loading rate-law models from: {rate_path}")
    rate_best, rate_gt = load_best_rate_model(rate_path)
    rate_best_eq = rate_best["equation_optimized"] if rate_best else None
    rate_gt_eq = rate_gt["equation_optimized"] if rate_gt else None
    if rate_best:
        print(f"  best discovered: {rate_best_eq}  (AIC={rate_best['aic']:.2f})")
    if rate_gt:
        print(f"  ground truth:    {rate_gt_eq}  (AIC={rate_gt['aic']:.2f})")

    hof_conc_df = load_pareto_front(hof_conc_path)
    hof_rate_df = load_pareto_front(hof_rate_path)
    if hof_conc_df is None:
        print(f"  (note) concentration Pareto front not found at {hof_conc_path} — inset (a) will be omitted")
    if hof_rate_df is None:
        print(f"  (note) rate-law Pareto front not found at {hof_rate_path} — inset (c) will be omitted")

    fig = build_figure(
        t_data, A_data, B_data,
        t_deriv, A_deriv, B_deriv,
        hA_eq, hB_eq,
        rate_best_eq, rate_gt_eq,
        hof_conc_df, hof_rate_df,
        show_pareto_insets=args.show_pareto_insets,
    )

    fig.savefig(args.output, bbox_inches="tight", dpi=300)
    print(f"\nSaved figure to: {args.output}")


if __name__ == "__main__":
    main()