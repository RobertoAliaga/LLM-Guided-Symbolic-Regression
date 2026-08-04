"""
Visualization script for LLM-guided SR paper.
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

CASES = ["HoT", "DoNO", "SI", "Bio"]
CASE_LABELS = {
    "HoT":  "Hydrodealkylation\nof Toluene",
    "DoNO": "Decomposition\nof Nitrous Oxide",
    "SI":   "Theoretical\nIsomerisation",
    "Bio":  "Bacterial Protein\nProduction",
}
CASE_LABELS_SHORT = {
    "HoT":  "Hydrodealkylation",
    "DoNO": "Decomp. of N. Oxide",
    "SI":   "Isomerisation",
    "Bio":  "Bacterial Prod.",
}
ALG_ORDER   = ["Baseline SR", "LLM-guided SR"]
ALG_XLABELS = ["Baseline\nSR", "LLM-guided\nSR"]

sns.set_theme(context="paper", style="whitegrid", font_scale=1.2,
              rc={"font.family": "sans-serif"})
PALETTE    = sns.color_palette("Set1")
ALG_COLORS = {a: PALETTE[i] for i, a in enumerate(ALG_ORDER)}

# figsize constants
FIG_FULL  = (7.0, 2.8)   # 1×4 horizontal, full page width
FIG_HALF  = (3.35, 2.8)  # single panel, half page width
FIG_2X2   = (6.7, 5.5)   # 2×2 subplots


# ── helpers ────────────────────────────────────────────────────────────────────

def fix_xticklabels(ax, labels):
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=9)

def alg_legend(ax):
    handles = [mpatches.Patch(color=ALG_COLORS[a], label=a) for a in ALG_ORDER]
    ax.legend(handles=handles, fontsize=8)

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
                d["algorithm"] = "LLM-guided SR" if variant == "with_LLM" else "Baseline SR"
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


# ── figures ────────────────────────────────────────────────────────────────────

def fig_iterations(results_df):
    """Figure 1: Iterations until termination — 1×4 full width."""
    fig, axes = plt.subplots(1, 4, figsize=FIG_FULL, sharey=False)
    fig.suptitle("Iterations until Termination", fontsize=11, fontweight="bold", y=1.02)

    for ax, case in zip(axes, CASES):
        sub = results_df[results_df["case_study"] == case].copy()
        sns.barplot(
            data=sub, x="algorithm", y="iterations",
            hue="algorithm", hue_order=ALG_ORDER, order=ALG_ORDER, palette=ALG_COLORS,
            capsize=0.1, err_kws={"linewidth": 1.5}, ax=ax, legend=False,
        )
        for i, alg in enumerate(ALG_ORDER):
            vals = sub[sub["algorithm"] == alg]["iterations"].dropna()
            ax.scatter([i] * len(vals), vals, color="white",
                       edgecolors=ALG_COLORS[alg], zorder=5, s=45, linewidths=1.2)
        ax.set_title(CASE_LABELS[case], fontsize=9)
        ax.set_xlabel("")
        ax.set_ylabel("Iterations" if case == "HoT" else "")
        fix_xticklabels(ax, ALG_XLABELS)

    fig.tight_layout()
    return fig


def fig_total_time(total_times_df):
    """Figure 2: Total wall-clock time until termination — 1×4 full width."""
    fig, axes = plt.subplots(1, 4, figsize=FIG_FULL, sharey=False)
    fig.suptitle("Total Wall-Clock Time Until Termination", fontsize=11, fontweight="bold", y=1.02)

    for ax, case in zip(axes, CASES):
        sub = total_times_df[total_times_df["case_study"] == case].copy()
        sns.barplot(
            data=sub, x="algorithm", y="total_time",
            hue="algorithm", hue_order=ALG_ORDER, order=ALG_ORDER, palette=ALG_COLORS,
            capsize=0.1, err_kws={"linewidth": 1.5}, ax=ax, legend=False,
        )
        for i, alg in enumerate(ALG_ORDER):
            vals = sub[sub["algorithm"] == alg]["total_time"].dropna()
            ax.scatter([i] * len(vals), vals, color="white",
                       edgecolors=ALG_COLORS[alg], zorder=5, s=45, linewidths=1.2)
        ax.set_title(CASE_LABELS[case], fontsize=9)
        ax.set_xlabel("")
        ax.set_ylabel("Time (s)" if case == "HoT" else "")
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
#                            (times_df["algorithm"] == "Baseline SR")]

#         with_   = times_df[(times_df["case_study"] == case) &
#                            (times_df["algorithm"] == "LLM-guided SR")]

#         # dos barras centradas alrededor del centro del grupo
#         center = pos + bar_w + 0.075
#         group_centers.append(center)

#         group_x = [pos, pos + bar_w + 0.15]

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
                           (times_df["algorithm"] == "Baseline SR")]
        with_   = times_df[(times_df["case_study"] == case) &
                           (times_df["algorithm"] == "LLM-guided SR")]
        center = pos + bar_w + 0.075
        group_centers.append(center)
        group_x = [pos, pos + bar_w + 0.15]
        groups = [
            (group_x[0], without, components_without, "Base"),
            (group_x[1], with_,   components_with,    "w/LLM"),
        ]
        for x, df_sub, comps, label in groups:
            x_pos.append(x)
            x_labels.append(label)
            for comp in comp_labels:
                if comp in comps and comp in df_sub.columns:
                    bar_data[comp].append(df_sub[comp].mean() / 60)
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
            -ax.get_ylim()[1] * 0.08,
            CASE_LABELS_SHORT[case].replace("\n", " "),
            ha="center", va="top", fontsize=7.5, fontweight="bold"
        )
    for i in range(len(group_centers) - 1):
        sp = (group_centers[i] + group_centers[i+1]) / 2
        ax.axvline(sp, color="gray", linewidth=0.8, linestyle="--", alpha=0.5)

    ax.set_xticks([x + bar_w/2 for x in x_pos])
    ax.set_xticklabels(x_labels, fontsize=8)
    ax.set_title("Mean Time per Iteration by Component",
                 fontsize=11, fontweight="bold")
    ax.set_ylabel("Mean Time per Iteration (min)")
    legend_handles = [
        mpatches.Patch(color=comp_colors[c], label=comp_labels[c])
        for c in comp_labels
    ]
    ax.legend(handles=legend_handles, fontsize=7, loc="upper right")
    fig.tight_layout()
    return fig


# def fig_r2(metrics_df):
#     """Figure 4: R² comparison — 1×4 full width."""
#     fig, axes = plt.subplots(1, 4, figsize=(FIG_FULL), sharey=True)
#     fig.suptitle("Predictive Performance (R²)", fontsize=11, fontweight="bold", y=1.02)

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
    """Figure 4: R² comparison — 1×4 full width."""
    avg_iter = (
        results_df.groupby(["case_study", "algorithm"])["iterations"]
        .mean()
        .reset_index()
    )

    fig, axes = plt.subplots(1, 4, figsize=(FIG_FULL), sharey=True)
    fig.suptitle("Predictive Performance (R²)", fontsize=11, fontweight="bold", y=1.02)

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
        ax.set_ylabel("R²" if case == "HoT" else "")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Base", "w/LLM"], fontsize=9)

    # --- Guardar el rango original ANTES de anotar nada ---
    y_min, y_max = axes[0].get_ylim()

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
            y_top = alg_data["R2"].max()

            ax.text(
                i, y_top + 0.02 * (y_max - y_min), f"{mean_iter:.1f} iter.",
                ha="center", va="bottom", fontsize=7, color="dimgray",
                zorder=10,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=1),
            )

    # --- Expandir el límite superior (más espacio para el título y el texto) ---
    axes[0].set_ylim(y_min, y_max + 0.14 * (y_max - y_min))

    fig.tight_layout()
    return fig

def fig_wallclock_vs_iterations(times_df, results_df):
    """Figure 5: Cumulative wall-clock time vs iteration — 1×4 full width."""
    fig, axes = plt.subplots(1, 4, figsize=FIG_FULL, sharey=False)
    fig.suptitle("Cumulative Wall-Clock Time vs. Iteration", fontsize=12,
                 fontweight="bold", y=1.02)

    for ax, case in zip(axes, CASES):
        sub       = times_df[times_df["case_study"] == case].copy()
        runs_info = results_df[results_df["case_study"] == case][
            ["run", "algorithm", "iterations"]].copy()

        for _, row in runs_info.iterrows():
            run_data = sub[sub["run"] == row["run"]].sort_values("iteration")
            alg      = row["algorithm"]
            color    = ALG_COLORS[alg]
            ax.plot(run_data["iteration"], run_data["cumulative_time"],
                    color=color, alpha=0.7, linewidth=1.8)
            conv_row = run_data[run_data["iteration"] == row["iterations"]]
            if not conv_row.empty:
                ax.scatter(row["iterations"], conv_row["cumulative_time"].values[0],
                           color=color, zorder=5, s=50, marker="*")

        ax.set_title(CASE_LABELS[case], fontsize=10)
        ax.set_xlabel("Iteration", fontsize=10)
        ax.set_ylabel("Cumulative Time (s)" if case == "HoT" else "", fontsize=10)
        ax.tick_params(axis="both", labelsize=9)
        line_legend(ax)

    fig.tight_layout()
    return fig


def fig_iterations_grouped(results_df):
    """Figure 6: Iterations grouped bar — single plot."""
    fig, ax = plt.subplots(figsize=(7.0, 3.5))
    sns.barplot(
        data=results_df, x="case_study", y="iterations",
        hue="algorithm", hue_order=ALG_ORDER, palette=ALG_COLORS,
        order=CASES, capsize=0.08, err_kws={"linewidth": 1.5}, ax=ax, legend=False,
    )
    case_positions = {c: i for i, c in enumerate(CASES)}
    offsets = {"Baseline SR": -0.2, "LLM-guided SR": 0.2}
    for _, row in results_df.iterrows():
        x = case_positions[row["case_study"]] + offsets[row["algorithm"]]
        ax.scatter(x, row["iterations"], color="white",
                   edgecolors=ALG_COLORS[row["algorithm"]], zorder=5, s=45, linewidths=1.2)

    ax.set_title("Number of Iterations until Termination", fontsize=11, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Iterations")
    ax.set_xticks(range(len(CASES)))
    ax.set_xticklabels([CASE_LABELS[c] for c in CASES], fontsize=9)
    alg_legend(ax)
    fig.tight_layout()
    return fig

# def fig_iterations_grouped(results_df):
#     """Figure 6: Iterations grouped — horizontal dot plot with per-case connecting line."""
#     fig, ax = plt.subplots(figsize=(7.0, 3.5))

#     case_positions = {c: i for i, c in enumerate(CASES)}
#     offsets = {"Baseline SR": -0.15, "LLM-guided SR": 0.15}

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
    ax.set_xticklabels([CASE_LABELS[c] for c in CASES], fontsize=9)
    alg_legend(ax)
    fig.tight_layout()
    return fig


def fig_iteration_reduction(results_df):
    """Figure 8: Mean iteration reduction % — single plot."""
    rows = []
    for case in CASES:
        base = results_df[(results_df["case_study"] == case) &
                          (results_df["algorithm"] == "Baseline SR")]["iterations"].mean()
        llm  = results_df[(results_df["case_study"] == case) &
                          (results_df["algorithm"] == "LLM-guided SR")]["iterations"].mean()
        if base > 0:
            rows.append({"case_study": case, "reduction_pct": (base - llm) / base * 100})
    red_df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(3.35, 2.8))
    bars = ax.bar(range(len(CASES)), red_df["reduction_pct"],
                  color=[PALETTE[2]] * len(CASES), width=0.5, edgecolor="white")
    for bar, val in zip(bars, red_df["reduction_pct"]):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.set_title("Mean Iteration Reduction (%)", fontsize=10, fontweight="bold")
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
    """Figure 9: Cumulative computation time per run in minutes — 2×2."""
    fig, axes = plt.subplots(2, 2, figsize=FIG_2X2)
    axes = axes.flatten()
    fig.suptitle("Cumulative Wall-Clock Time per Run (min)", fontsize=11, fontweight="bold")

    for ax, case in zip(axes, CASES):
        sub = times_df[times_df["case_study"] == case].copy()
        sub["cumulative_min"] = sub["cumulative_time"] / 60
        runs_info = results_df[results_df["case_study"] == case][
            ["run", "algorithm", "iterations"]].copy()

        for _, row in runs_info.iterrows():
            run_data = sub[sub["run"] == row["run"]].sort_values("iteration")
            alg      = row["algorithm"]
            color    = ALG_COLORS[alg]
            ax.plot(run_data["iteration"], run_data["cumulative_min"],
                    color=color, alpha=0.7, linewidth=1.5)
            conv_row = run_data[run_data["iteration"] == row["iterations"]]
            if not conv_row.empty:
                ax.scatter(row["iterations"], conv_row["cumulative_min"].values[0],
                           color=color, zorder=5, s=45, marker="*")

        ax.set_title(CASE_LABELS[case], fontsize=9)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Cumulative Time (min)")
        line_legend(ax)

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
    offsets = {"Baseline SR": -0.2, "LLM-guided SR": 0.2}
    for _, row in df.iterrows():
        x = case_positions[row["case_study"]] + offsets[row["algorithm"]]
        ax.scatter(x, row["total_min"], color="white",
                   edgecolors=ALG_COLORS[row["algorithm"]], zorder=5, s=45, linewidths=1.2)

    ax.set_title("Total Time until Termination", fontsize=11, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Time (min)")
    ax.set_xticks(range(len(CASES)))
    ax.set_xticklabels([CASE_LABELS[c] for c in CASES], fontsize=9)
    alg_legend(ax)
    fig.tight_layout()
    return fig


def fig_iterations_vs_time(results_df, total_times_df):
    """Figure 11: Iterations vs total computation time for all 32 runs."""
    df = results_df.merge(total_times_df[["run", "total_time"]], on="run", how="left")
    df["total_min"] = df["total_time"] / 60
    markers = {"HoT": "o", "DoNO": "s", "SI": "^", "Bio": "D"}

    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    for case in CASES:
        for alg in ALG_ORDER:
            sub = df[(df["case_study"] == case) & (df["algorithm"] == alg)]
            ax.scatter(sub["iterations"], sub["total_min"],
                       color=ALG_COLORS[alg], marker=markers[case],
                       s=90, alpha=0.85, edgecolors="white", linewidths=0.6)

    for alg in ALG_ORDER:
        sub = df[df["algorithm"] == alg]
        add_enclosing_ellipse(ax, sub["iterations"], sub["total_min"],
                               color=ALG_COLORS[alg])

    alg_handles  = [mpatches.Patch(color=ALG_COLORS[a], label=a) for a in ALG_ORDER]
    case_handles = [Line2D([0], [0], marker=markers[c], color="gray", linestyle="None",
                           markersize=8, label=CASE_LABELS[c].replace("\n", " "))
                    for c in CASES]
    leg1 = ax.legend(handles=alg_handles, loc="upper left", fontsize=11, title="Algorithm", title_fontsize=12)
    ax.add_artist(leg1)
    ax.legend(handles=case_handles, loc="lower right", fontsize=11, title="Case Study", title_fontsize=12)

    ax.set_title("Iterations vs Total Computation Time (all 32 runs)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Iterations until Termination", fontsize=12)
    ax.set_ylabel("Total Time (min)", fontsize=12)
    ax.tick_params(axis="both", labelsize=11)
    fig.tight_layout()
    return fig


def fig_heatmap_metric(metrics_df, metric, results_df):
    """Heatmap of a single metric — 2×2 subplots."""
    SPECIES_ORDER = {
        "HoT":  ["CT", "CH", "CB", "CM"],
        "DoNO": ["CN2O", "CN2", "CO2"],
        "SI":   ["CA", "CB"],
        "Bio":  ["B", "S", "P"],
    }
    cmap = "RdYlGn" if metric == "R2" else "YlOrRd_r"

    fig, axes = plt.subplots(2, 2, figsize=FIG_2X2)
    axes = axes.flatten()
    fig.suptitle(f"Heatmap: {metric} by Run and Species", fontsize=11, fontweight="bold")

    for ax, case in zip(axes, CASES):
        sub     = metrics_df[metrics_df["case_study"] == case].copy()
        species = SPECIES_ORDER[case]
        baseline_runs = results_df[(results_df["case_study"] == case) &
                                   (results_df["algorithm"] == "Baseline SR")]["run"].tolist()
        llm_runs      = results_df[(results_df["case_study"] == case) &
                                   (results_df["algorithm"] == "LLM-guided SR")]["run"].tolist()
        run_order  = baseline_runs + llm_runs
        pivot      = sub.pivot_table(index="species", columns="run",
                                     values=metric, aggfunc="mean")
        pivot      = pivot.reindex(index=species, columns=run_order)
        col_labels = [f"R{r}\n(B)" if r in baseline_runs else f"R{r}\n(L)"
                      for r in run_order]
        sns.heatmap(pivot, ax=ax, cmap=cmap, annot=True, fmt=".3f",
                    linewidths=0.5, linecolor="white",
                    xticklabels=col_labels, yticklabels=species,
                    cbar_kws={"shrink": 0.8})
        ax.axvline(len(baseline_runs), color="black", linewidth=2)
        ax.set_title(CASE_LABELS[case].replace("\n", " "), fontsize=9)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(axis="x", labelsize=8)
        ax.tick_params(axis="y", labelsize=8)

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
    rng = np.random.default_rng(42)
    case_positions = {c: i for i, c in enumerate(CASES)}
    offsets = {"Baseline SR": -0.2, "LLM-guided SR": 0.2}
    for _, row in results_df.iterrows():
        x = (case_positions[row["case_study"]] + offsets[row["algorithm"]]
             + rng.uniform(-0.03, 0.03))
        ax.scatter(x, row["iterations"], s=50, facecolors="white",
                   edgecolors=ALG_COLORS[row["algorithm"]], linewidths=1.2, zorder=5)

    ax.set_title("Number of Iterations until Termination", fontsize=11, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Iterations")
    ax.set_xticks(range(len(CASES)))
    ax.set_xticklabels([CASE_LABELS[c] for c in CASES], fontsize=9)
    alg_legend(ax)
    fig.tight_layout()
    return fig


# ── main ───────────────────────────────────────────────────────────────────────

def main(csv_dir, output):
    print(f"\nLoading CSVs from: {csv_dir}")
    results_df     = load_results(csv_dir)
    metrics_df     = load_metrics(csv_dir)
    times_df       = load_times(csv_dir)
    total_times_df = compute_total_times(times_df, results_df)

    print("Generating figures...")
    figures = [
        ("Iterations until Termination",       fig_iterations(results_df)),
        ("Total Wall-Clock Time",               fig_total_time(total_times_df)),
        ("Time Breakdown per Component",        fig_time_breakdown(times_df)),
        ("R2 Comparison",                       fig_r2(metrics_df, results_df)),
        ("Cumulative Time vs Iterations",       fig_wallclock_vs_iterations(times_df, results_df)),
        ("Iterations Grouped",                  fig_iterations_grouped(results_df)),
        ("Iterations Boxplot",                  fig_iterations_boxplot(results_df)),
        ("Iteration Reduction",                 fig_iteration_reduction(results_df)),
        ("Cumulative Time Minutes",             fig_cumulative_time_minutes(times_df, results_df)),
        ("Total Time Single",                   fig_total_time_single(total_times_df)),
        ("Iterations vs Total Time",            fig_iterations_vs_time(results_df, total_times_df)),
        ("Heatmap R2",                          fig_heatmap_metric(metrics_df, "R2", results_df)),
        ("Heatmap RMSE",                        fig_heatmap_metric(metrics_df, "RMSE", results_df)),
        ("Heatmap MAE",                         fig_heatmap_metric(metrics_df, "MAE", results_df)),
        ("Iterations Pointplot",                fig_iterations_grouped_a(results_df)),
    ]

    # Save individual PDFs
    out_dir = os.path.dirname(os.path.abspath(output))
    for title, fig in figures:
        filename = title.lower().replace(" ", "_") + ".pdf"
        fig.savefig(os.path.join(out_dir, filename), bbox_inches="tight", dpi=600)
        plt.close(fig)
        print(f"  ✓  {filename}")

    # Save combined PDF
    # Re-generate figures for combined PDF
    figures2 = [
        ("Iterations until Termination",       fig_iterations(results_df)),
        ("Total Wall-Clock Time",               fig_total_time(total_times_df)),
        ("Time Breakdown per Component",        fig_time_breakdown(times_df)),
        ("R2 Comparison",                       fig_r2(metrics_df, results_df)),
        ("Cumulative Time vs Iterations",       fig_wallclock_vs_iterations(times_df, results_df)),
        ("Iterations Grouped",                  fig_iterations_grouped(results_df)),
        ("Iterations Boxplot",                  fig_iterations_boxplot(results_df)),
        ("Iteration Reduction",                 fig_iteration_reduction(results_df)),
        ("Cumulative Time Minutes",             fig_cumulative_time_minutes(times_df, results_df)),
        ("Total Time Single",                   fig_total_time_single(total_times_df)),
        ("Iterations vs Total Time",            fig_iterations_vs_time(results_df, total_times_df)),
        ("Heatmap R2",                          fig_heatmap_metric(metrics_df, "R2", results_df)),
        ("Heatmap RMSE",                        fig_heatmap_metric(metrics_df, "RMSE", results_df)),
        ("Heatmap MAE",                         fig_heatmap_metric(metrics_df, "MAE", results_df)),
        ("Iterations Pointplot",                fig_iterations_grouped_a(results_df)),
    ]
    with pdf_backend.PdfPages(output) as pdf:
        for title, fig in figures2:
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

    print(f"\nAll figures saved. Combined PDF: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate figures for LLM-guided SR paper")
    parser.add_argument("--csv_dir", default="./csv",       help="Directory with CSV files")
    parser.add_argument("--output",  default="figures.pdf", help="Output PDF path")
    args = parser.parse_args()
    main(args.csv_dir, args.output)