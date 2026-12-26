"""
Mann-Whitney U tests on the number of experiments (tested initial conditions).

  1. Case studies:  DASyR-LLM vs ADoK-S
  2. Ablations:     each configuration vs ADoK-S (Bio)
  3. Ablations:     each configuration vs full DASyR-LLM (Bio)

Two-sided p-values from the exact permutation distribution of U, valid with tied
values and small samples. Holm correction is applied within each of the 3 families.

Usage: python mann_whitney.py --csv_dir csv2
Needs results.csv and ablation_results.csv in csv_dir.
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ALPHA = 0.05
CASES = {
    "HoT":  "Hydrodealkylation",
    "DoNO": "Nitrous oxide decomposition",
    "SI":   "Isomerisation",
    "Bio":  "Bacterial protein production",
    "Surf": "Surface-catalysed reaction",
    "Anon": "Anonymised hydrodealkylation",
}
ABLATIONS = [
    "ADoK-S, three SR repetitions", "Smaller LLM (Qwen3-8B)", "No critique",
    "LLM only, with data", "LLM only, without data",
    "Less-informed prompt, level 1", "Less-informed prompt, level 2",
    "Less-informed prompt, level 3",
]


def mann_whitney_exact(x, y):
    """U of x and exact two-sided p-value (all possible group assignments, with ties)."""
    n, m = len(x), len(y)
    ranks = np.rint(2 * rankdata(np.concatenate([x, y]))).astype(int)  # doubled: integers
    # ways[k][s] = number of subsets of k runs whose (doubled) ranks add up to s
    ways = [[0] * (ranks.sum() + 1) for _ in range(n + 1)]
    ways[0][0] = 1
    for r in ranks:
        for k in range(n, 0, -1):
            for s in range(len(ways[k]) - 1, r - 1, -1):
                ways[k][s] += ways[k - 1][s - r]
    observed = ranks[:n].sum()
    centre = n * (n + m + 1)                      # expected (doubled) rank sum under H0
    extreme = sum(w for s, w in enumerate(ways[n]) if abs(s - centre) >= abs(observed - centre))
    return observed / 2 - n * (n + 1) / 2, extreme / sum(ways[n])


def holm(p):
    """Holm-adjusted p-values."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty(len(p))
    out[order] = np.minimum(adjusted, 1)
    return out


def experiments(df):
    """Two initial experiments + one after every unsuccessful iteration."""
    return df["iterations"].to_numpy() + 1


def experiments_censored(df):
    """Same, but non-converged runs rank above every converged run (sensitivity check)."""
    return experiments(df) + (df["converged"] == "No").to_numpy()


def compare(name, test, reference):
    x, y = experiments(test), experiments(reference)
    u, p = mann_whitney_exact(x, y)
    _, p_cens = mann_whitney_exact(experiments_censored(test), experiments_censored(reference))
    return {
        "comparison": name, "n_test": len(x), "n_ref": len(y),
        "mean_test": x.mean(), "mean_ref": y.mean(),
        "median_test": np.median(x), "median_ref": np.median(y),
        "U": u,
        "P_fewer": 1 - u / (len(x) * len(y)),     # P(test < ref) + 0.5 P(tie)
        "p": p, "p_censored": p_cens,
    }


def family(title, rows):
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df["p"])
    df["p_censored_holm"] = holm(df["p_censored"])
    df["significant"] = np.where(df["p_holm"] < ALPHA, "Yes", "No")
    df.insert(0, "family", title)
    print(f"\n{title}")
    print(df.drop(columns="family").to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    return df


def main(csv_dir, output):
    results = pd.read_csv(os.path.join(csv_dir, "results.csv"))
    ablation = pd.read_csv(os.path.join(csv_dir, "ablation_results.csv"))

    def runs(case, alg):
        return results[(results["case_study"] == case) & (results["algorithm"] == alg)]

    def config(name):
        return ablation[ablation["configuration"] == name]

    tables = [
        family("Case studies: DASyR-LLM vs ADoK-S",
               [compare(label, runs(c, "DASyR-LLM"), runs(c, "ADoK-S")) for c, label in CASES.items()]),
        family("Ablations vs ADoK-S",
               [compare(a, config(a), runs("Bio", "ADoK-S")) for a in ABLATIONS]),
        family("Ablations vs full DASyR-LLM",
               [compare(a, config(a), runs("Bio", "DASyR-LLM")) for a in ABLATIONS]),
    ]
    pd.concat(tables).to_csv(output, index=False)
    print(f"\nSaved: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Mann-Whitney U tests for the DASyR-LLM paper")
    parser.add_argument("--csv_dir", default="./csv", help="Directory with CSV files")
    parser.add_argument("--output", default="mann_whitney.csv", help="Output CSV path")
    args = parser.parse_args()
    main(args.csv_dir, args.output)
