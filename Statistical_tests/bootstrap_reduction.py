"""Bootstrap confidence intervals for the reduction in total experiments.

Usage:  python bootstrap_reduction.py run_mapping.csv

For each case study, the runs of ADoK-S and DASyR-LLM are resampled
independently with replacement, and the percentage reduction in the mean
number of experiments is recomputed for every resample. The 95% CI is given
by the 2.5th and 97.5th percentiles (percentile bootstrap).
"""
import sys

import numpy as np
import pandas as pd

N_BOOT = 100_000
SEED = 42
CONF = 95

CASES = {
    "HoT": "Hydrodealkylation",
    "DoNO": "Nitrous oxide decomposition",
    "SI": "Isomerisation",
    "Bio": "Bacterial protein production",
    "Surf": "Surface-catalysed reaction",
    "Anon": "Anonymised hydrodealkylation",
}


def reduction(baseline_mean, llm_mean):
    return 100 * (1 - llm_mean / baseline_mean)


def bootstrap_ci(baseline, llm, rng):
    b = rng.choice(baseline, size=(N_BOOT, len(baseline))).mean(axis=1)
    m = rng.choice(llm, size=(N_BOOT, len(llm))).mean(axis=1)
    tail = (100 - CONF) / 2
    return np.percentile(reduction(b, m), [tail, 100 - tail])


def main(path):
    df = pd.read_csv(path)
    # Two initial experiments + one after each unsuccessful iteration.
    # Non-converged runs have iterations = 12, i.e. 13 experiments.
    df["experiments"] = df["iterations"] + 1

    rng = np.random.default_rng(SEED)
    rows = []
    for key, name in CASES.items():
        case = df[df["case_study"] == key]
        base = case.loc[case["algorithm"] == "ADoK-S", "experiments"].to_numpy()
        llm = case.loc[case["algorithm"] == "DASyR-LLM", "experiments"].to_numpy()
        low, high = bootstrap_ci(base, llm, rng)
        rows.append({
            "case_study": name,
            "n_ADoK-S": len(base),
            "n_DASyR-LLM": len(llm),
            "mean_exp_ADoK-S": base.mean(),
            "mean_exp_DASyR-LLM": llm.mean(),
            "reduction_%": reduction(base.mean(), llm.mean()),
            "CI_low_%": low,
            "CI_high_%": high,
        })

    out = pd.DataFrame(rows).round(1)
    print(out.to_string(index=False))
    out.to_csv("bootstrap_results.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
