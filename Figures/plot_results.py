"""
Visualization script for DASyR-LLM paper.
Generates a single PDF with all figures.

Usage:
    python plot_results.py --csv_dir ./csv --output figures.pdf
"""

import os
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.backends.backend_pdf as pdf_backend
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
import matplotlib.patches as mpatches
import seaborn as sns
import numpy as np

# ── setup ─────────────────────────────────────────────────────────────────────

# Same order as the run numbering (1-120) in the SI tables
CASES = ["HoT", "DoNO", "SI", "Bio", "Surf", "Anon"]
MAX_ITER = 12   # iteration budget
N_INITIAL_EXP = 2   # experiments available before the first iteration
CASE_LABELS = {
    "HoT":  "Hydrodealkylation\nof Toluene",
    "DoNO": "Decomposition\nof Nitrous Oxide",
    "SI":   "Theoretical\nIsomerisation",
    "Bio":  "Bacterial Protein\nProduction",
    "Surf": "Theoretical Surface-\nCatalysed Reaction",
    "Anon": "Anonymised Hydro-\ndealkylation of Toluene",
}
CASE_LABELS_AXIS = {   # narrower version, for x-axis ticks
    **CASE_LABELS,
    "Surf": "Theoretical\nSurface-Catalysed\nReaction",
    "Anon": "Anonymised\nHydrodealkylation\nof Toluene",
}
CASE_LABELS_SHORT = {
    "HoT":  "Hydrodealkylation",
    "DoNO": "Decomp. of N. Oxide",
    "SI":   "Isomerisation",
    "Bio":  "Bacterial Prod.",
    "Surf": "Surface-Catalysed",
    "Anon": "Anon. Hydrodealk.",
}
CASE_LABELS_LINE = {
    "HoT":  "Hydrodealkylation of toluene",
    "DoNO": "Decomposition of nitrous oxide",
    "SI":   "Theoretical isomerisation",
    "Bio":  "Bacterial protein production",
    "Surf": "Theoretical surface-catalysed reaction",
    "Anon": "Anonymised hydrodealkylation of toluene",
}
ALG_ORDER   = ["ADoK-S", "DASyR-LLM"]
ALG_XLABELS = ["ADoK-S", "DASyR-LLM"]

sns.set_theme(context="paper", style="whitegrid", font_scale=1.2,
              rc={"font.family": "sans-serif",
                  "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                  "pdf.fonttype": 42})
PALETTE    = sns.color_palette("Set1")
ALG_COLORS = {a: PALETTE[i] for i, a in enumerate(ALG_ORDER)}
# seaborn softens bar fills (saturation=0.75); use the same tone in the matplotlib bars
BAR_COLORS = {a: sns.desaturate(c, 0.75) for a, c in ALG_COLORS.items()}

# figsize constants
FIG_GRID  = (7.0, 5.0)   # 2×3 subplots (one per case study), full page width
FIG_HALF  = (3.35, 2.8)  # single panel, half page width


# ── helpers ────────────────────────────────────────────────────────────────────

def fix_xticklabels(ax, labels):
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=9)

def spread(vals, step, width, decimals=0):
    """Horizontal offsets so that runs with (nearly) equal values stay visible."""
    vals = np.asarray(vals, dtype=float)
    off  = np.zeros(len(vals))
    key  = np.round(vals, decimals)
    for v in np.unique(key):
        idx = np.where(key == v)[0]
        n   = len(idx)
        st  = min(step, width / max(n - 1, 1))
        off[idx] = (np.arange(n) - (n - 1) / 2) * st
    return off

def scatter_runs(ax, x, vals, alg, s=22, step=0.13, width=0.7, bin_frac=None):
    """Individual runs as hollow markers around position x."""
    vals = np.asarray(vals, dtype=float)
    key  = vals if bin_frac is None else np.round(vals / (bin_frac * ax.get_ylim()[1]))
    ax.scatter(x + spread(key, step, width), vals, color="white",
               edgecolors=ALG_COLORS[alg], zorder=5, s=s, linewidths=1.0)

def end_marker(ax, x, y, converged, color):
    """Star = ground truth found; cross = budget exhausted without converging."""
    if converged == "Yes":
        ax.scatter(x, y, color=color, zorder=5, s=45, marker="*")
    else:
        ax.scatter(x, y, color=color, zorder=5, s=28, marker="x", linewidths=1.4)

def curves_legend(fig):
    handles = [Line2D([0], [0], color=ALG_COLORS[a], linewidth=1.8, label=a) for a in ALG_ORDER]
    handles += [Line2D([0], [0], marker="*", color="dimgray", linestyle="None", markersize=8, label="Converged"),
                Line2D([0], [0], marker="x", color="dimgray", linestyle="None", markersize=6, label="Not converged")]
    fig.legend(handles=handles, fontsize=9, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.05), frameon=False)

def alg_legend(ax):
    handles = [mpatches.Patch(color=ALG_COLORS[a], label=a) for a in ALG_ORDER]
    ax.legend(handles=handles, fontsize=8, ncol=2, frameon=False,
              loc="upper center", bbox_to_anchor=(0.5, -0.17))

def line_legend(ax):
    handles = [Line2D([0], [0], color=ALG_COLORS[a], linewidth=1.5, label=a)
               for a in ALG_ORDER]
    ax.legend(handles=handles, fontsize=9)

def add_cov_ellipse(ax, x, y, color, n_std=2, alpha=0.15, lw=2):
    x = np.asarray(x)
    y = np.asarray(y)
    cov = np.cov(x, y)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals  = vals[order]
    vecs  = vecs[:, order]
    angle = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    width, height = 2 * n_std * np.sqrt(vals)
    ellipse = mpatches.Ellipse(
        xy=(np.mean(x), np.mean(y)),
        width=width, height=height, angle=angle,
        facecolor=color, edgecolor=color,
        lw=lw, alpha=alpha, zorder=0,
    )
    ax.add_patch(ellipse)

def _min_enclosing_ellipse(points, tol=1e-4, max_iter=1000):
    """
    Compute the minimum-volume enclosing ellipse (MVEE) for a set of 2D points
    using the Khachiyan algorithm. Returns center, width, height, angle
    (ready to build a matplotlib Ellipse patch), purely geometric — no
    statistical meaning.
    """
    points = np.asarray(points, dtype=float)
    n, d = points.shape

    # Handle degenerate cases (too few / collinear points)
    if n < 3:
        cx, cy = points.mean(axis=0)
        return (cx, cy), 0.3, 0.3, 0.0

    Q = np.vstack([points.T, np.ones(n)])
    u = np.ones(n) / n

    for _ in range(max_iter):
        X = Q @ np.diag(u) @ Q.T
        M = np.diag(Q.T @ np.linalg.inv(X) @ Q)
        j = np.argmax(M)
        max_M = M[j]
        step = (max_M - d - 1) / ((d + 1) * (max_M - 1))
        new_u = (1 - step) * u
        new_u[j] += step
        if np.linalg.norm(new_u - u) < tol:
            u = new_u
            break
        u = new_u

    center = points.T @ u
    A = np.linalg.inv(
        (points - center).T @ np.diag(u) @ (points - center)
    ) / d

    # Eigen-decomposition to get ellipse geometry
    eigvals, eigvecs = np.linalg.eigh(A)
    order = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]

    width, height = 2.0 / np.sqrt(eigvals)
    angle = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))

    return tuple(center), width, height, angle


def add_enclosing_ellipse(ax, x, y, color, pad=1.08, **kwargs):
    """
    Draw the minimum-volume ellipse that encloses all (x, y) experimental
    points. Purely geometric (not a confidence/covariance ellipse).
    `pad` slightly inflates the ellipse to guarantee all points fall inside
    despite numerical tolerance.
    """
    points = np.column_stack([np.asarray(x), np.asarray(y)])
    center, width, height, angle = _min_enclosing_ellipse(points)

    ellipse = mpatches.Ellipse(
        xy=center, width=width * pad, height=height * pad, angle=angle,
        facecolor=color, edgecolor=color, alpha=0.15, linewidth=1.5,
        zorder=1, **kwargs,
    )
    ax.add_patch(ellipse)
    return ellipse


# ── data loading ───────────────────────────────────────────────────────────────

def load_results(csv_dir):
    df = pd.read_csv(os.path.join(csv_dir, "results.csv"))
    df["case_label"] = df["case_study"].map(CASE_LABELS)
    df["algorithm"]  = df["algorithm"].str.strip()
    return df

def load_metrics(csv_dir):
    dfs = []
    for case in CASES:
        path = os.path.join(csv_dir, f"metrics_{case}.csv")
        if os.path.exists(path):
            dfs.append(pd.read_csv(path))
    df = pd.concat(dfs, ignore_index=True)
    df["case_label"] = df["case_study"].map(CASE_LABELS)
    df["algorithm"]  = df["algorithm"].str.strip()
    return df

def load_times(csv_dir):
    dfs = []
    for case in CASES:
        for variant in ["without_LLM", "with_LLM"]:
            path = os.path.join(csv_dir, f"times_{case}_{variant}.csv")
            if os.path.exists(path):
                d = pd.read_csv(path)
                d["variant"]   = variant
                d["algorithm"] = "DASyR-LLM" if variant == "with_LLM" else "ADoK-S"
                dfs.append(d)
    df = pd.concat(dfs, ignore_index=True)
    df["case_label"] = df["case_study"].map(CASE_LABELS)
    return df

def compute_total_times(times_df, results_df):
    rows = []
    for _, res in results_df.iterrows():
        run = res["run"]
        run_times = times_df[times_df["run"] == run]
        if run_times.empty:
            continue
        rows.append({
            "run":        run,
            "case_study": res["case_study"],
            "case_label": res["case_label"],
            "algorithm":  res["algorithm"],
            "total_time": run_times["cumulative_time"].max(),
        })
    return pd.DataFrame(rows)


def check_data(results_df, metrics_df, times_df):
    """Stop with a clear message if the CSVs are missing, outdated or mixed."""
    problems = []
    for col in ("converged", "final_model_from_llm"):
        if col not in results_df.columns:
            problems.append(f"results.csv: missing column '{col}' (old version of the file)")
    ref = results_df.set_index("run")
    for name, df in (("results.csv", results_df), ("metrics_*.csv", metrics_df)):
        old = sorted(set(df["algorithm"]) - set(ALG_ORDER))
        if old:
            problems.append(f"{name}: unexpected algorithm names {old}; expected {ALG_ORDER}")
    for case in CASES:
        for alg in ALG_ORDER:
            runs = set(results_df[(results_df["case_study"] == case) & (results_df["algorithm"] == alg)]["run"])
            if not runs:
                problems.append(f"results.csv: no runs for {case} / {alg}")
            for name, df in (("metrics", metrics_df), ("times", times_df)):
                got = set(df[(df["case_study"] == case) & (df["algorithm"] == alg)]["run"])
                if got != runs:
                    problems.append(f"{name} files, {case} / {alg}: runs do not match results.csv "
                                    f"({len(got)} found, {len(runs)} expected)")
    last = times_df.groupby("run")["iteration"].max()
    bad = [int(q) for q in ref.index if q in last.index and last[q] != ref.loc[q, "iterations"]]
    if bad:
        problems.append(f"times files: number of iterations differs from results.csv in runs {bad}")
    if problems:
        raise SystemExit("\nProblems in the CSV folder:\n  - " + "\n  - ".join(problems))


# ── figures ────────────────────────────────────────────────────────────────────

def fig_iterations(results_df):
    """Figure 1: Iterations until termination — 2×3 full width."""
    fig, axes = plt.subplots(2, 3, figsize=FIG_GRID, sharey=False)
    axes = axes.flatten()
    fig.suptitle("Iterations until Termination", fontsize=11, fontweight="bold", y=0.985)

    for ax, case in zip(axes, CASES):
        sub = results_df[results_df["case_study"] == case].copy()
        sns.barplot(
            data=sub, x="algorithm", y="iterations",
            hue="algorithm", hue_order=ALG_ORDER, order=ALG_ORDER, palette=ALG_COLORS,
            capsize=0.1, err_kws={"linewidth": 1.5}, ax=ax, legend=False,
        )
        for i, alg in enumerate(ALG_ORDER):
            vals = sub[sub["algorithm"] == alg]["iterations"].dropna()
            scatter_runs(ax, i, vals, alg)
        ax.set_title(CASE_LABELS[case], fontsize=9)
        ax.set_xlabel("")
        ax.set_ylabel("Iterations" if ax.get_subplotspec().is_first_col() else "")
        fix_xticklabels(ax, ALG_XLABELS)

    fig.tight_layout()
    return fig


def fig_total_time(total_times_df):
    """Figure 2: Total wall-clock time until termination — 2×3 full width."""
    fig, axes = plt.subplots(2, 3, figsize=FIG_GRID, sharey=False)
    axes = axes.flatten()
    fig.suptitle("Total Wall-Clock Time Until Termination", fontsize=11, fontweight="bold", y=0.985)

    for ax, case in zip(axes, CASES):
        sub = total_times_df[total_times_df["case_study"] == case].copy()
        sns.barplot(
            data=sub, x="algorithm", y="total_time",
            hue="algorithm", hue_order=ALG_ORDER, order=ALG_ORDER, palette=ALG_COLORS,
            capsize=0.1, err_kws={"linewidth": 1.5}, ax=ax, legend=False,
        )
        for i, alg in enumerate(ALG_ORDER):
            vals = sub[sub["algorithm"] == alg]["total_time"].dropna()
            scatter_runs(ax, i, vals, alg, bin_frac=0.05)
        ax.set_title(CASE_LABELS[case], fontsize=9)
        ax.set_xlabel("")
        ax.set_ylabel("Time (s)" if ax.get_subplotspec().is_first_col() else "")
        fix_xticklabels(ax, ALG_XLABELS)

    fig.tight_layout()
    return fig


# def fig_time_breakdown(times_df):
#     """Figure 3: Stacked bar of mean time per component."""

#     comp_labels = {
#         "sr_time":        "SR",
#         "llm_time":       "LLM",
#         "param_est_time": "Param. Est.",
#         "mbdoe_time":     "MBDoE",
#     }

#     components_without = ["sr_time", "mbdoe_time"]
#     components_with    = ["sr_time", "llm_time", "param_est_time", "mbdoe_time"]

#     comp_palette = sns.color_palette("tab10", 4)
#     comp_colors  = {c: comp_palette[i] for i, c in enumerate(comp_labels.keys())}

#     bar_w = 0.5
#     gap = 0.9

#     x_pos = []
#     x_labels = []
#     bar_data = {c: [] for c in comp_labels}

#     group_centers = []

#     pos = 0

#     for case in CASES:

#         without = times_df[(times_df["case_study"] == case) &
#                            (times_df["algorithm"] == "ADoK-S")]

#         with_   = times_df[(times_df["case_study"] == case) &
#                            (times_df["algorithm"] == "DASyR-LLM")]

#         # dos barras centradas alrededor del centro del grupo
#         center = pos + bar_w + 0.175
#         group_centers.append(center)

#         group_x = [pos, pos + bar_w + 0.35]

#         groups = [
#             (group_x[0], without, components_without, "Base"),
#             (group_x[1], with_,   components_with,    "w/LLM"),
#         ]

#         for x, df_sub, comps, label in groups:
#             x_pos.append(x)
#             x_labels.append(label)

#             for comp in comp_labels:
#                 if comp in comps and comp in df_sub.columns:
#                     bar_data[comp].append(df_sub[comp].mean() / 60)
#                 else:
#                     bar_data[comp].append(0)

#         pos += 2 * bar_w + gap

#     fig, ax = plt.subplots(figsize=(7.0, 3.5))

#     bottoms = [0] * len(x_pos)

#     for comp, label in comp_labels.items():
#         ax.bar(
#             [x + bar_w/2 for x in x_pos],
#             bar_data[comp],
#             bottom=bottoms,
#             color=comp_colors[comp],
#             width=bar_w,
#         )
#         bottoms = [b + v for b, v in zip(bottoms, bar_data[comp])]

#     # group labels centrados
#     for i, case in enumerate(CASES):
#         ax.text(
#             group_centers[i],
#             -ax.get_ylim()[1] * 0.08,
#             CASE_LABELS_SHORT[case].replace("\n", " "),
#             ha="center",
#             va="top",
#             fontsize=7.5,
#             fontweight="bold"
#         )

#     # separadores entre grupos
#     for i in range(len(group_centers) - 1):
#         sp = (group_centers[i] + group_centers[i+1]) / 2
#         ax.axvline(sp, color="gray", linewidth=0.8, linestyle="--", alpha=0.5)

#     ax.set_xticks([x + bar_w/2 for x in x_pos])
#     ax.set_xticklabels(x_labels, fontsize=8)

#     ax.set_title("Mean Time per Iteration by Component",
#                  fontsize=11, fontweight="bold")
#     ax.set_ylabel("Mean Time per Iteration (min)")

#     legend_handles = [
#         mpatches.Patch(color=comp_colors[c], label=comp_labels[c])
#         for c in comp_labels
#     ]
#     ax.legend(handles=legend_handles, fontsize=7, loc="upper right")

#     fig.tight_layout()
#     return fig

def fig_time_breakdown(times_df):
    """Figure 3: Stacked bar of mean time per component, with error bar on total."""
    comp_labels = {
        "sr_time":        "SR",
        "llm_time":       "LLM",
        "param_est_time": "Param. Est.",
        "mbdoe_time":     "MBDoE",
    }
    components_without = ["sr_time", "mbdoe_time"]
    components_with    = ["sr_time", "llm_time", "param_est_time", "mbdoe_time"]
    comp_palette = sns.color_palette("tab10", 4)
    comp_colors  = {c: comp_palette[i] for i, c in enumerate(comp_labels.keys())}
    bar_w = 0.5
    gap = 0.9
    x_pos = []
    x_labels = []
    bar_data = {c: [] for c in comp_labels}
    bar_err  = []   # <-- error del total por barra
    group_centers = []
    pos = 0
    for case in CASES:
        without = times_df[(times_df["case_study"] == case) &
                           (times_df["algorithm"] == "ADoK-S")]
        with_   = times_df[(times_df["case_study"] == case) &
                           (times_df["algorithm"] == "DASyR-LLM")]
        center = pos + bar_w + 0.175
        group_centers.append(center)
        group_x = [pos, pos + bar_w + 0.35]
        groups = [
            (group_x[0], without, components_without, "ADoK-S"),
            (group_x[1], with_,   components_with,    "DASyR-LLM"),
        ]
        for x, df_sub, comps, label in groups:
            x_pos.append(x)
            x_labels.append(label)
            for comp in comp_labels:
                if comp in comps and comp in df_sub.columns:
                    # componente no ejecutado en una iteración = 0 s, así la barra suma el total medio
                    bar_data[comp].append(df_sub[comp].fillna(0).mean() / 60)
                else:
                    bar_data[comp].append(0)
            # --- total por corrida (fila a fila), no suma de medias ---
            valid_comps = [c for c in comps if c in df_sub.columns]
            per_run_total = df_sub[valid_comps].sum(axis=1) / 60
            n = len(per_run_total)
            sem = per_run_total.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0
            bar_err.append(sem)
        pos += 2 * bar_w + gap

    fig, ax = plt.subplots(figsize=(7.0, 3.5))
    bottoms = [0] * len(x_pos)
    for comp, label in comp_labels.items():
        ax.bar(
            [x + bar_w/2 for x in x_pos],
            bar_data[comp],
            bottom=bottoms,
            color=comp_colors[comp],
            width=bar_w,
        )
        bottoms = [b + v for b, v in zip(bottoms, bar_data[comp])]

    # --- barra de error sobre el total apilado ---
    ax.errorbar(
        [x + bar_w/2 for x in x_pos], bottoms, yerr=bar_err,
        fmt="none", ecolor="black", elinewidth=1.2, capsize=3, zorder=6,
    )

    for i, case in enumerate(CASES):
        ax.text(
            group_centers[i],
            -ax.get_ylim()[1] * 0.085,
            CASE_LABELS_SHORT[case].replace("\n", " "),
            ha="center", va="top", fontsize=6.8, fontweight="bold"
        )
    for i in range(len(group_centers) - 1):
        sp = (group_centers[i] + group_centers[i+1]) / 2
        ax.axvline(sp, color="gray", linewidth=0.8, linestyle="--", alpha=0.5)

    ax.set_xticks([x + bar_w/2 for x in x_pos])
    ax.set_xticklabels(x_labels, fontsize=6)
    ax.set_title("Mean Time per Iteration by Component",
                 fontsize=11, fontweight="bold")
    ax.set_ylabel("Mean Time per Iteration (min)")
    legend_handles = [
        mpatches.Patch(color=comp_colors[c], label=comp_labels[c])
        for c in comp_labels
    ]
    ax.legend(handles=legend_handles, fontsize=7, loc="upper left")
    fig.tight_layout()
    return fig


# def fig_r2(metrics_df):
#     """Figure 4: R² comparison — 2×3 full width."""
#     fig, axes = plt.subplots(1, 4, figsize=(FIG_FULL), sharey=True)
#     fig.suptitle("Predictive Performance (R²)", fontsize=11, fontweight="bold", y=0.985)

#     for ax, case in zip(axes, CASES):
#         sub = metrics_df[metrics_df["case_study"] == case].copy()
#         sns.boxplot(
#             data=sub, x="algorithm", y="R2",
#             hue="algorithm", hue_order=ALG_ORDER, order=ALG_ORDER, palette=ALG_COLORS,
#             width=0.5, fliersize=0, ax=ax, legend=False, linewidth=0.8,
#         )
#         sns.stripplot(
#             data=sub, x="algorithm", y="R2",
#             order=ALG_ORDER, color="black",
#             size=2.5, alpha=0.6, jitter=True, ax=ax,
#         )
#         ax.set_title(CASE_LABELS[case], fontsize=9)
#         ax.set_xlabel("")
#         ax.set_ylabel("R²" if case == "HoT" else "")
#         ax.set_xticks([0, 1])
#         ax.set_xticklabels(["Base", "w/LLM"], fontsize=9)

#     fig.tight_layout()
#     return fig

def fig_r2(metrics_df, results_df):
    """Figure 4: R² comparison — 2×3 full width."""
    avg_iter = (
        results_df.groupby(["case_study", "algorithm"])["iterations"]
        .mean()
        .reset_index()
    )

    fig, axes = plt.subplots(2, 3, figsize=FIG_GRID, sharey=True)
    axes = axes.flatten()
    fig.suptitle("Predictive Performance (R²)", fontsize=11, fontweight="bold", y=0.985)

    for ax, case in zip(axes, CASES):
        sub = metrics_df[metrics_df["case_study"] == case].copy()
        sns.boxplot(
            data=sub, x="algorithm", y="R2",
            hue="algorithm", hue_order=ALG_ORDER, order=ALG_ORDER, palette=ALG_COLORS,
            width=0.5, fliersize=0, ax=ax, legend=False, linewidth=0.8,
        )
        sns.stripplot(
            data=sub, x="algorithm", y="R2",
            order=ALG_ORDER, color="black",
            size=2.5, alpha=0.6, jitter=True, ax=ax,
        )

        ax.set_title(CASE_LABELS[case], fontsize=9)
        ax.set_xlabel("")
        ax.set_ylabel("R²" if ax.get_subplotspec().is_first_col() else "")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(ALG_XLABELS, fontsize=9)

    # --- Un solo eje para todos los casos; las anotaciones van a la misma altura ---
    r2 = metrics_df.loc[metrics_df["case_study"].isin(CASES), "R2"]
    y_min = np.floor((r2.min() - 0.001) * 200) / 200   # múltiplo de 0.005 hacia abajo
    axes[0].set_ylim(y_min, 1.0045)
    axes[0].yaxis.set_major_locator(ticker.MultipleLocator(0.01))
    axes[0].yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))

    # --- Anotar iteraciones promedio arriba de cada caja ---
    for ax, case in zip(axes, CASES):
        sub = metrics_df[metrics_df["case_study"] == case].copy()
        for i, alg in enumerate(ALG_ORDER):
            match = avg_iter[(avg_iter["case_study"] == case) & (avg_iter["algorithm"] == alg)]
            if match.empty:
                continue
            mean_iter = match["iterations"].values[0]

            alg_data = sub[sub["algorithm"] == alg]
            if alg_data.empty:
                continue

            ax.text(
                i, 1.001, f"{mean_iter:.1f} iter.",
                ha="center", va="bottom", fontsize=7, color="dimgray",
                zorder=10,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=1),
            )


    fig.tight_layout()
    return fig

def fig_wallclock_vs_iterations(times_df, results_df):
    """Figure 5: Cumulative wall-clock time vs iteration — 2×3 full width."""
    fig, axes = plt.subplots(2, 3, figsize=FIG_GRID, sharey=False)
    axes = axes.flatten()
    fig.suptitle("Cumulative Wall-Clock Time vs. Iteration", fontsize=12,
                 fontweight="bold", y=0.985)

    for ax, case in zip(axes, CASES):
        sub       = times_df[times_df["case_study"] == case].copy()
        runs_info = results_df[results_df["case_study"] == case][
            ["run", "algorithm", "iterations", "converged"]].copy()

        for _, row in runs_info.iterrows():
            run_data = sub[sub["run"] == row["run"]].sort_values("iteration")
            alg      = row["algorithm"]
            color    = ALG_COLORS[alg]
            ax.plot(run_data["iteration"], run_data["cumulative_time"],
                    color=color, alpha=0.7, linewidth=1.8)
            conv_row = run_data[run_data["iteration"] == row["iterations"]]
            if not conv_row.empty:
                end_marker(ax, row["iterations"], conv_row["cumulative_time"].values[0],
                           row["converged"], color)

        ax.set_title(CASE_LABELS[case], fontsize=10)
        ax.set_xlabel("Iteration", fontsize=10)
        ax.set_ylabel("Cumulative Time (s)" if ax.get_subplotspec().is_first_col() else "", fontsize=10)
        ax.tick_params(axis="both", labelsize=9)
        ax.set_xticks(range(0, MAX_ITER + 1, 3))

    curves_legend(fig)
    fig.tight_layout()
    return fig


# def fig_iterations_grouped(results_df):
#     """Figure 6: Iterations grouped — horizontal dot plot with per-case connecting line."""
#     fig, ax = plt.subplots(figsize=(7.0, 3.5))

#     case_positions = {c: i for i, c in enumerate(CASES)}
#     offsets = {"ADoK-S": -0.15, "DASyR-LLM": 0.15}

#     for algo in ALG_ORDER:
#         sub = results_df[results_df["algorithm"] == algo]

#         for case in CASES:
#             case_sub = sub[sub["case_study"] == case]
#             if case_sub.empty:
#                 continue

#             y = case_positions[case] + offsets[algo]
#             x_vals = case_sub["iterations"].values

#             # Línea horizontal que une los puntos de este caso+algoritmo
#             ax.plot(
#                 [x_vals.min(), x_vals.max()], [y, y],
#                 color=ALG_COLORS[algo], linewidth=1.8, zorder=4,
#             )

#             # Puntos individuales (distribución) sobre la línea
#             ax.scatter(
#                 x_vals, np.full_like(x_vals, y, dtype=float),
#                 color="white", edgecolors=ALG_COLORS[algo],
#                 linewidths=1.2, s=45, zorder=5,
#             )

#     ax.set_title("Number of Iterations until Termination", fontsize=11, fontweight="bold")
#     ax.set_ylabel("")
#     ax.set_xlabel("Iterations")
#     ax.set_yticks(range(len(CASES)))
#     ax.set_yticklabels([CASE_LABELS[c] for c in CASES], fontsize=9)
#     ax.invert_yaxis()
#     alg_legend(ax)
#     fig.tight_layout()
#     return fig


def fig_iterations_boxplot(results_df):
    """Figure 7: Distribution of iterations — single plot."""
    fig, ax = plt.subplots(figsize=(7.0, 3.5))
    sns.boxplot(
        data=results_df, x="case_study", y="iterations",
        hue="algorithm", hue_order=ALG_ORDER, palette=ALG_COLORS,
        order=CASES, width=0.5, fliersize=0, ax=ax, legend=False,
    )
    sns.stripplot(
        data=results_df, x="case_study", y="iterations",
        hue="algorithm", hue_order=ALG_ORDER, palette=ALG_COLORS,
        order=CASES, dodge=True, size=6, alpha=0.7, ax=ax, legend=False,
    )
    ax.set_title("Distribution of Iterations until Termination", fontsize=11, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Iterations")
    ax.set_xticks(range(len(CASES)))
    ax.set_xticklabels([CASE_LABELS_AXIS[c] for c in CASES], fontsize=7)
    alg_legend(ax)
    fig.tight_layout()
    return fig


def n_experiments(iterations):
    """
    Total experiments used by a run. Every run starts with N_INITIAL_EXP experiments
    and one more is added after each unsuccessful iteration (none after the last one).
    """
    return N_INITIAL_EXP + iterations - 1


def fig_experiment_reduction(results_df):
    """Figure 8: Reduction (%) in the mean total number of experiments — single plot."""
    results_df = results_df.assign(experiments=n_experiments(results_df["iterations"]))
    rows = []
    for case in CASES:
        base = results_df[(results_df["case_study"] == case) &
                          (results_df["algorithm"] == "ADoK-S")]["experiments"].mean()
        llm  = results_df[(results_df["case_study"] == case) &
                          (results_df["algorithm"] == "DASyR-LLM")]["experiments"].mean()
        if base > 0:
            rows.append({"case_study": case, "reduction_pct": (base - llm) / base * 100})
            print(f"  {case:5s} experiments: {base:5.2f} -> {llm:5.2f}  ({(base - llm) / base * 100:.1f}% fewer)")
    red_df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    bars = ax.bar(range(len(CASES)), red_df["reduction_pct"],
                  color=[PALETTE[2]] * len(CASES), width=0.5, edgecolor="white")
    for bar, val in zip(bars, red_df["reduction_pct"]):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.set_title("Reduction in Mean Number of Experiments", fontsize=10, fontweight="bold")
    ax.set_ylabel("Reduction (%)")
    ax.set_xlabel("")
    ax.set_xticks(range(len(CASES)))
    ax.set_xticklabels([CASE_LABELS_SHORT[c] for c in CASES], fontsize=8, rotation=30, ha="right")
    ax.set_ylim(0, max(red_df["reduction_pct"]) * 1.2)
    ax.axhline(0, color="black", linewidth=0.8)
    plt.subplots_adjust(bottom=0.25)
    fig.tight_layout()
    return fig


def fig_cumulative_time_minutes(times_df, results_df):
    """Figure 9: Cumulative computation time per run in minutes — 2×3."""
    fig, axes = plt.subplots(2, 3, figsize=FIG_GRID)
    axes = axes.flatten()
    fig.suptitle("Cumulative Wall-Clock Time per Run (min)", fontsize=11, fontweight="bold")

    for ax, case in zip(axes, CASES):
        sub = times_df[times_df["case_study"] == case].copy()
        sub["cumulative_min"] = sub["cumulative_time"] / 60
        runs_info = results_df[results_df["case_study"] == case][
            ["run", "algorithm", "iterations", "converged"]].copy()

        for _, row in runs_info.iterrows():
            run_data = sub[sub["run"] == row["run"]].sort_values("iteration")
            alg      = row["algorithm"]
            color    = ALG_COLORS[alg]
            ax.plot(run_data["iteration"], run_data["cumulative_min"],
                    color=color, alpha=0.7, linewidth=1.5)
            conv_row = run_data[run_data["iteration"] == row["iterations"]]
            if not conv_row.empty:
                end_marker(ax, row["iterations"], conv_row["cumulative_min"].values[0],
                           row["converged"], color)

        ax.set_title(CASE_LABELS[case], fontsize=9)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Cumulative Time (min)" if ax.get_subplotspec().is_first_col() else "")
        ax.set_xticks(range(0, MAX_ITER + 1, 3))

    curves_legend(fig)
    fig.tight_layout()
    return fig


def fig_total_time_single(total_times_df):
    """Figure 10: Total time to termination — single plot."""
    df = total_times_df.copy()
    df["total_min"] = df["total_time"] / 60

    fig, ax = plt.subplots(figsize=(7.0, 3.5))
    sns.barplot(
        data=df, x="case_study", y="total_min",
        hue="algorithm", hue_order=ALG_ORDER, palette=ALG_COLORS,
        order=CASES, capsize=0.08, err_kws={"linewidth": 1.5}, ax=ax, legend=False,
    )
    case_positions = {c: i for i, c in enumerate(CASES)}
    offsets = {"ADoK-S": -0.2, "DASyR-LLM": 0.2}
    for (case, alg), g in df.groupby(["case_study", "algorithm"]):
        scatter_runs(ax, case_positions[case] + offsets[alg], g["total_min"], alg,
                     s=16, step=0.055, width=0.36, bin_frac=0.03)

    ax.set_title("Total Time until Termination", fontsize=11, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Time (min)")
    ax.set_xticks(range(len(CASES)))
    ax.set_xticklabels([CASE_LABELS_AXIS[c] for c in CASES], fontsize=7)
    alg_legend(ax)
    fig.tight_layout()
    return fig


def fig_iterations_vs_time(results_df, total_times_df):
    """Figure 11: Iterations vs total computation time for all 120 runs."""
    df = results_df.merge(total_times_df[["run", "total_time"]], on="run", how="left")
    df["total_min"] = df["total_time"] / 60
    markers = {"HoT": "o", "DoNO": "s", "SI": "^", "Bio": "D", "Surf": "P", "Anon": "v"}

    fig, ax = plt.subplots(figsize=(7.0, 6.2))
    for case in CASES:
        for alg in ALG_ORDER:
            sub = df[(df["case_study"] == case) & (df["algorithm"] == alg)]
            ax.scatter(sub["iterations"], np.log10(sub["total_min"]),
                       color=ALG_COLORS[alg], marker=markers[case],
                       s=55, alpha=0.75, edgecolors="white", linewidths=0.6)

    for alg in ALG_ORDER:
        sub = df[df["algorithm"] == alg]
        add_enclosing_ellipse(ax, sub["iterations"], np.log10(sub["total_min"]),
                               color=ALG_COLORS[alg])

    alg_handles  = [mpatches.Patch(color=ALG_COLORS[a], label=a) for a in ALG_ORDER]
    case_handles = [Line2D([0], [0], marker=markers[c], color="gray", linestyle="None",
                           markersize=8, label=CASE_LABELS_LINE[c])
                    for c in CASES]
    fig.legend(handles=alg_handles, loc="upper center", bbox_to_anchor=(0.5, 0.215),
               ncol=2, fontsize=13, frameon=False)
    fig.legend(handles=case_handles, loc="upper center", bbox_to_anchor=(0.5, 0.16),
               ncol=2, fontsize=11.5, frameon=False, columnspacing=1.2, handletextpad=0.3)
    # y holds log10(minutes): the runs span about two orders of magnitude
    ticks = [2, 5, 10, 20, 50, 100, 200, 500, 1000]
    ax.set_yticks(np.log10(ticks))
    ax.set_yticklabels([str(t) for t in ticks])
    ax.set_xticks(range(0, MAX_ITER + 1, 2))

    ax.set_title("Iterations vs Total Computation Time (all 120 runs)", fontsize=15, fontweight="bold")
    ax.set_xlabel("Iterations until Termination", fontsize=14)
    ax.set_ylabel("Total Time (min, log scale)", fontsize=14)
    ax.tick_params(axis="both", labelsize=13)
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    return fig


def fig_heatmap_metric(metrics_df, metric, results_df):
    """Heatmap of a single metric — one row per case study."""
    SPECIES_ORDER = {
        "HoT":  ["CT", "CH", "CB", "CM"],
        "DoNO": ["CN2O", "CN2", "CO2"],
        "SI":   ["CA", "CB"],
        "Bio":  ["B", "S", "P"],
        "Surf": ["CA", "CB", "CC"],
        "Anon": ["CA", "CB", "CC", "CD"],
    }
    cmap = "RdYlGn" if metric == "R2" else "YlOrRd_r"

    fig, axes = plt.subplots(
        len(CASES), 1, figsize=(7.6, 10.5),
        gridspec_kw={"height_ratios": [len(SPECIES_ORDER[c]) + 1.2 for c in CASES]})
    fig.suptitle(f"Heatmap: {metric} by Run and Species", fontsize=11, fontweight="bold")

    for ax, case in zip(axes, CASES):
        sub     = metrics_df[metrics_df["case_study"] == case].copy()
        species = SPECIES_ORDER[case]
        baseline_runs = results_df[(results_df["case_study"] == case) &
                                   (results_df["algorithm"] == "ADoK-S")]["run"].tolist()
        llm_runs      = results_df[(results_df["case_study"] == case) &
                                   (results_df["algorithm"] == "DASyR-LLM")]["run"].tolist()
        run_order  = baseline_runs + llm_runs
        pivot      = sub.pivot_table(index="species", columns="run",
                                     values=metric, aggfunc="mean")
        pivot      = pivot.reindex(index=species, columns=run_order)
        col_labels = [f"R{r}"
                      for r in run_order]
        sns.heatmap(pivot, ax=ax, cmap=cmap, annot=True, fmt=".3f", annot_kws={"fontsize": 5.5},
                    linewidths=0.5, linecolor="white",
                    xticklabels=col_labels, yticklabels=species,
                    cbar_kws={"shrink": 0.9, "pad": 0.015})
        ax.collections[0].colorbar.ax.tick_params(labelsize=6.5)
        ax.axvline(len(baseline_runs), color="black", linewidth=2)
        ax.set_title(f"{CASE_LABELS_LINE[case]}   (left: ADoK-S, right: DASyR-LLM)", fontsize=8)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(axis="x", labelsize=6.5)
        ax.tick_params(axis="y", labelsize=7, rotation=0)

    fig.tight_layout()
    return fig


def fig_iterations_grouped_a(results_df):
    """Figure 15: Pointplot mean ± SD with individual runs."""
    fig, ax = plt.subplots(figsize=(7.0, 3.5))
    sns.pointplot(
        data=results_df, x="case_study", y="iterations",
        hue="algorithm", hue_order=ALG_ORDER, palette=ALG_COLORS,
        order=CASES, errorbar="sd", dodge=0.4, linestyle="none",
        markers="o", err_kws={"linewidth": 1.5}, ax=ax, legend=False,
    )
    case_positions = {c: i for i, c in enumerate(CASES)}
    offsets = {"ADoK-S": -0.2, "DASyR-LLM": 0.2}
    for (case, alg), g in results_df.groupby(["case_study", "algorithm"]):
        scatter_runs(ax, case_positions[case] + offsets[alg], g["iterations"], alg,
                     s=18, step=0.055, width=0.36)

    ax.set_title("Number of Iterations until Termination", fontsize=11, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Iterations")
    ax.set_xticks(range(len(CASES)))
    ax.set_xticklabels([CASE_LABELS_AXIS[c] for c in CASES], fontsize=7)
    alg_legend(ax)
    fig.tight_layout()
    return fig


# ── new figures ────────────────────────────────────────────────────────────────

def _clean(ax, grid):
    ax.grid(False)
    ax.grid(True, axis=grid, color="0.85", linewidth=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("black")
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(bottom=True, left=True, labelsize=8, length=3, color="black")


def fig_convergence_curves(results_df):
    """Share of runs that have found the ground truth after n iterations."""
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.4), sharex=True, sharey=True)
    n = np.arange(0, MAX_ITER + 1)
    styles = {"ADoK-S": "--", "DASyR-LLM": "-"}
    for ax, case in zip(axes.flatten(), CASES):
        for alg in ALG_ORDER:
            g    = results_df[(results_df["case_study"] == case) & (results_df["algorithm"] == alg)]
            conv = g.loc[g["converged"] == "Yes", "iterations"].to_numpy()
            pct  = [100 * (conv <= k).sum() / len(g) for k in n]
            ax.step(n, pct, where="post", color=ALG_COLORS[alg], linestyle=styles[alg],
                    linewidth=1.8, alpha=0.7, clip_on=False, zorder=3)
        _clean(ax, "y")
        ax.set_title(CASE_LABELS_LINE[case], fontsize=8)
        ax.set_xlim(0, MAX_ITER)
        ax.set_ylim(-3, 103)
        ax.set_xticks(range(0, MAX_ITER + 1, 2))
        ax.set_yticks(range(0, 101, 25))
        if ax.get_subplotspec().is_first_col():
            ax.set_ylabel("Converged runs (%)", fontsize=8)
        if ax.get_subplotspec().is_last_row():
            ax.set_xlabel("Number of iterations", fontsize=8)
    handles = [Line2D([0], [0], color=ALG_COLORS[a], linestyle=styles[a], linewidth=1.8, alpha=0.7, label=a)
               for a in ALG_ORDER]
    fig.suptitle("Converged Runs vs. Number of Iterations", fontsize=11, fontweight="bold", y=0.985)
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=1.5)
    fig.legend(handles=handles, ncol=2, loc="lower center", fontsize=9, frameon=False)
    return fig


def fig_iterations_budget(results_df):
    """Mean iterations (95% CI), individual runs and runs that never converged."""
    fig, ax = plt.subplots(figsize=(7.0, 3.7))
    sns.barplot(
        data=results_df, x="case_study", y="iterations",
        hue="algorithm", hue_order=ALG_ORDER, palette=ALG_COLORS,
        order=CASES, errorbar=("ci", 95), seed=0, capsize=0.12,
        err_kws={"linewidth": 1.3, "color": "0.2"}, ax=ax, legend=False,
    )
    offsets = {"ADoK-S": -0.2, "DASyR-LLM": 0.2}
    for i, case in enumerate(CASES):
        for alg in ALG_ORDER:
            g = results_df[(results_df["case_study"] == case) & (results_df["algorithm"] == alg)]
            g = g.sort_values("converged", ascending=False)   # converged runs first
            v = g["iterations"].to_numpy(dtype=float)
            x = i + offsets[alg] + spread(v, 0.06, 0.34)
            ok = (g["converged"] == "Yes").to_numpy()
            ax.scatter(x[ok], v[ok], s=16, color="white", edgecolors=ALG_COLORS[alg],
                       linewidths=1.0, zorder=5)
            ax.scatter(x[~ok], v[~ok], s=17, color="black", marker="x", linewidths=1.2, zorder=6)

    ax.set_title("Number of Iterations until Termination", fontsize=11, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Iterations")
    ax.set_ylim(0, MAX_ITER + 0.8)
    ax.set_yticks(range(0, MAX_ITER + 1, 2))
    ax.grid(False, axis="x")
    ax.axhline(MAX_ITER, color="0.45", linestyle="--", linewidth=1.0, zorder=1)
    ax.set_xticks(range(len(CASES)))
    ax.set_xticklabels([CASE_LABELS_AXIS[c] for c in CASES], fontsize=8)
    handles = [mpatches.Patch(color=BAR_COLORS[a], label=a) for a in ALG_ORDER]
    handles += [Line2D([0], [0], marker="x", linestyle="None", color="black", markersize=5,
                       markeredgewidth=1.2, label="Not converged"),
                Line2D([0], [0], color="0.45", linestyle="--", linewidth=1.0,
                       label=f"Iteration budget ({MAX_ITER})")]
    ax.legend(handles=handles, fontsize=8.5, ncol=4, frameon=False,
              loc="upper center", bbox_to_anchor=(0.5, -0.19))
    fig.tight_layout()
    return fig


def fig_llm_contribution(results_df):
    """(a) Origin of the final model; (b) iterations with an LLM candidate in the top 2."""
    df = results_df[results_df["algorithm"] == "DASyR-LLM"].copy()
    df["pct"] = 100 * df["llm_iterations"] / df["iterations"]
    c_llm, c_sr = BAR_COLORS["DASyR-LLM"], BAR_COLORS["ADoK-S"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 4.0), sharey=True)
    for i, case in enumerate(CASES):
        g  = df[df["case_study"] == case]
        nl = int((g["final_model_from_llm"] == "Yes").sum())
        ns = len(g) - nl
        for left, val, col in ((0, nl, c_llm), (nl, ns, c_sr)):
            if val:
                a.barh(i, val, left=left, height=0.6, color=col, edgecolor="white", linewidth=0.8, zorder=2)
                a.text(left + val / 2, i, str(val), ha="center", va="center", fontsize=8, zorder=4,
                       bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none"))
        b.barh(i, g["pct"].mean(), height=0.6, color=c_llm, zorder=2)
        b.scatter(g["pct"], i + spread(g["pct"], 0.08, 0.62), s=11, color="white",
                  edgecolors=ALG_COLORS["DASyR-LLM"], linewidths=0.8, zorder=5, clip_on=False)
    for ax in (a, b):
        _clean(ax, "x")
    a.set_yticks(range(len(CASES)))
    a.set_yticklabels([CASE_LABELS_LINE[c] for c in CASES], fontsize=7.5)
    a.invert_yaxis()
    b.tick_params(labelleft=False)
    a.set_xlim(0, 10)
    a.set_xticks(range(0, 11, 2))
    b.set_xlim(0, 103)
    b.set_xticks(range(0, 101, 25))
    a.set_xlabel("Number of DASyR-LLM runs", fontsize=8)
    b.set_xlabel("Iterations with an LLM\ncandidate in the top 2 (%)", fontsize=8)
    kw = dict(fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              ncol=2, columnspacing=1.0, handletextpad=0.5)
    a.legend(handles=[mpatches.Patch(color=c_llm, label="Final model from LLM"),
                      mpatches.Patch(color=c_sr, label="Final model from SR")], **kw)
    b.legend(handles=[mpatches.Patch(color=c_llm, label="Mean of 10 runs"),
                      Line2D([0], [0], marker="o", linestyle="None", markerfacecolor="white",
                             markeredgecolor=ALG_COLORS["DASyR-LLM"], markersize=4.5, label="Individual run")], **kw)
    for ax, t in ((a, "a"), (b, "b")):
        ax.text({"a": -0.12, "b": -0.03}[t], 1.03, t, transform=ax.transAxes, fontsize=10, fontweight="bold", ha="right")
    fig.suptitle("LLM Contribution to Model Discovery", fontsize=11, fontweight="bold", y=0.985)
    fig.tight_layout(w_pad=2.0)
    return fig


def fig_iterations_llm(results_df):
    """(a) Iterations until termination; (b) origin of the final model of DASyR-LLM."""
    fig, (a, b) = plt.subplots(2, 1, figsize=(7.0, 5.6), sharex=True,
                               gridspec_kw={"height_ratios": [2, 1]})

    # (a) mean iterations (95% CI), individual runs and runs that never converged
    sns.barplot(
        data=results_df, x="case_study", y="iterations",
        hue="algorithm", hue_order=ALG_ORDER, palette=ALG_COLORS,
        order=CASES, errorbar=("ci", 95), seed=0, capsize=0.12,
        err_kws={"linewidth": 1.3, "color": "0.2"}, ax=a, legend=False,
    )
    offsets = {"ADoK-S": -0.2, "DASyR-LLM": 0.2}
    for i, case in enumerate(CASES):
        for alg in ALG_ORDER:
            g = results_df[(results_df["case_study"] == case) & (results_df["algorithm"] == alg)]
            g = g.sort_values("converged", ascending=False)   # converged runs first
            v = g["iterations"].to_numpy(dtype=float)
            x = i + offsets[alg] + spread(v, 0.06, 0.34)
            ok = (g["converged"] == "Yes").to_numpy()
            a.scatter(x[ok], v[ok], s=16, color="white", edgecolors=ALG_COLORS[alg],
                      linewidths=1.0, zorder=5)
            a.scatter(x[~ok], v[~ok], s=17, color="black", marker="x", linewidths=1.2, zorder=6)
    a.axhline(MAX_ITER, color="0.45", linestyle="--", linewidth=1.0, zorder=1)
    a.set_ylim(0, MAX_ITER + 0.8)
    a.set_yticks(range(0, MAX_ITER + 1, 2))
    a.set_ylabel("Iterations")
    a.tick_params(labelbottom=False)
    handles_a = [mpatches.Patch(color=BAR_COLORS[alg], label=alg) for alg in ALG_ORDER]
    handles_a += [Line2D([0], [0], marker="x", linestyle="None", color="black", markersize=5,
                         markeredgewidth=1.2, label="Not converged"),
                  Line2D([0], [0], color="0.45", linestyle="--", linewidth=1.0,
                         label=f"Iteration budget ({MAX_ITER})")]

    # (b) origin of the final model (grey for SR: red already means ADoK-S in panel a)
    c_llm, c_sr = BAR_COLORS["DASyR-LLM"], "0.72"
    df = results_df[results_df["algorithm"] == "DASyR-LLM"]
    for i, case in enumerate(CASES):
        g  = df[df["case_study"] == case]
        nl = int((g["final_model_from_llm"] == "Yes").sum())
        ns = len(g) - nl
        for bottom, val, col in ((0, nl, c_llm), (nl, ns, c_sr)):
            if val:
                b.bar(i, val, bottom=bottom, width=0.5, color=col, edgecolor="white",
                      linewidth=0.8, zorder=2)
                b.text(i, bottom + val / 2, str(val), ha="center", va="center", fontsize=8.5,
                       color="white" if col == c_llm else "black", zorder=4)
    b.set_ylim(0, 10)
    b.set_yticks(range(0, 11, 5))
    b.set_ylabel("DASyR-LLM\nruns")
    b.set_xlabel("")
    b.set_xticks(range(len(CASES)))
    b.set_xticklabels([CASE_LABELS_AXIS[c] for c in CASES], fontsize=8)
    handles_b = [mpatches.Patch(color=c_llm, label="Final model from LLM"),
                 mpatches.Patch(color=c_sr, label="Final model from SR")]

    for ax, letter, handles in ((a, "(a)", handles_a), (b, "(b)", handles_b)):
        ax.grid(False, axis="x")
        ax.set_axisbelow(True)
        ax.legend(handles=handles, fontsize=8.5, ncol=4, frameon=False,
                  loc="lower center", bbox_to_anchor=(0.5, 0.99))
        ax.text(-0.10, 1.05 if letter == "b" else 1.03, letter, transform=ax.transAxes, fontsize=11, fontweight="bold")
    fig.align_ylabels((a, b))
    fig.tight_layout(h_pad=1.0)
    return fig


# ── main ───────────────────────────────────────────────────────────────────────

def main(csv_dir, output):
    print(f"\nLoading CSVs from: {csv_dir}")
    results_df     = load_results(csv_dir)
    metrics_df     = load_metrics(csv_dir)
    times_df       = load_times(csv_dir)
    check_data(results_df, metrics_df, times_df)
    total_times_df = compute_total_times(times_df, results_df)

    print("Generating figures...")
    figures = [
        ("Iterations until Termination",       fig_iterations(results_df)),
        ("Total Wall-Clock Time",               fig_total_time(total_times_df)),
        ("Time Breakdown per Component",        fig_time_breakdown(times_df)),
        ("R2 Comparison",                       fig_r2(metrics_df, results_df)),
        ("Cumulative Time vs Iterations",       fig_wallclock_vs_iterations(times_df, results_df)),
        ("Iterations Boxplot",                  fig_iterations_boxplot(results_df)),
        ("Experiment Reduction",                fig_experiment_reduction(results_df)),
        ("Cumulative Time Minutes",             fig_cumulative_time_minutes(times_df, results_df)),
        ("Total Time Single",                   fig_total_time_single(total_times_df)),
        ("Iterations vs Total Time",            fig_iterations_vs_time(results_df, total_times_df)),
        ("Heatmap R2",                          fig_heatmap_metric(metrics_df, "R2", results_df)),
        ("Heatmap RMSE",                        fig_heatmap_metric(metrics_df, "RMSE", results_df)),
        ("Heatmap MAE",                         fig_heatmap_metric(metrics_df, "MAE", results_df)),
        ("Iterations Pointplot",                fig_iterations_grouped_a(results_df)),
        ("Fig Convergence Curves",              fig_convergence_curves(results_df)),
        ("Fig Iterations",                      fig_iterations_budget(results_df)),
        ("Fig Iterations LLM",                  fig_iterations_llm(results_df)),
        ("Fig LLM Contribution",                fig_llm_contribution(results_df)),
    ]

    # Save individual PDFs and the combined one
    out_dir = os.path.dirname(os.path.abspath(output))
    with pdf_backend.PdfPages(output) as pdf:
        for title, fig in figures:
            filename = title.lower().replace(" ", "_") + ".pdf"
            fig.savefig(os.path.join(out_dir, filename), bbox_inches="tight", dpi=600)
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
            print(f"  ✓  {filename}")

    print(f"\nAll figures saved. Combined PDF: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate figures for DASyR-LLM paper")
    parser.add_argument("--csv_dir", default="./csv",       help="Directory with CSV files")
    parser.add_argument("--output",  default="figures.pdf", help="Output PDF path")
    args = parser.parse_args()
    main(args.csv_dir, args.output)