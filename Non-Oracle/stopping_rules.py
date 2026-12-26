"""Search for a non-oracle stopping rule on the theoretical surface-catalysed
case, from the output of evaluate_criteria.py and structure_repeats.py.

A rule is a quantity, a threshold and a patience: stop at the first iteration
at which the condition has held for `patience` iterations in a row. Each rule is
scored against what a run would have cost without any rule at all, which is the
full 12-iteration budget, since the oracle is not available in operation:

  saved  -- iterations not spent, summed over the runs where the rule fired;
  harm   -- runs stopped before the iteration at which the oracle accepted the
            model, that is, before the right model had been found;
  missed -- converged runs where the rule never fired, so the budget was spent.

The oracle is used only to score, never to decide. Thresholds are also chosen
leave-one-run-out, which is the honest number to report: with 20 runs a
threshold tuned on all of them is fitted to the test set.

    python stopping_rules.py
"""
import csv, json
from collections import defaultdict

CRITERIA = "criteria_results.csv"
STRUCTURE = "structure_repeats.csv"
BUDGET = 12
OUT_SUMMARY = "stopping_rules_summary.csv"
OUT_DETAIL = "stopping_rules_detail.csv"

# quantity, direction: "below" stops when it drops under the threshold,
# "above" when it rises over it
QUANTITIES = [
    ("mbdoe_diff", "below"),
    ("mbdoe_vs_previous", "below"),
    ("r2_inside", "above"),
    ("r2_outside50", "above"),
    ("r2_border", "above"),
    ("r2_outside", "above"),
    ("structure_repeated_loose", "above"),
]
PATIENCES = (1, 2, 3)


def number(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None          # blank, nan, or an "error: ..." cell


def load():
    """One record per run: the oracle iteration and each quantity as a series."""
    rows = defaultdict(dict)
    for fname in (CRITERIA, STRUCTURE):
        try:
            fh = open(fname)
        except FileNotFoundError:
            if fname == CRITERIA:
                raise SystemExit(f"{fname} not found: run evaluate_criteria.py first")
            print(f"note: {STRUCTURE} not found, skipping the structure rule")
            continue
        with fh:
            for r in csv.DictReader(fh):
                rows[(int(r["run"]), int(r["iteration"]))].update(r)

    runs = {}
    for (run, it), r in rows.items():
        d = runs.setdefault(run, {"algorithm": r.get("algorithm", ""),
                                  "oracle": number(r.get("converged_at_iteration")),
                                  "series": defaultdict(dict)})
        for q, _ in QUANTITIES:
            d["series"][q][it] = number(r.get(q))
    return runs


def stop_iteration(series, direction, threshold, patience):
    """The first iteration at which the condition has held `patience` times."""
    streak = 0
    for it in sorted(series):
        v = series[it]
        hit = v is not None and (v < threshold if direction == "below"
                                 else v >= threshold)
        streak = streak + 1 if hit else 0
        if streak >= patience:
            return it
    return None


def score(runs, quantity, direction, threshold, patience, subset=None):
    saved = harm = missed = fired = 0
    detail = {}
    for run, d in runs.items():
        if subset is not None and run not in subset:
            continue
        stop = stop_iteration(d["series"][quantity], direction, threshold, patience)
        detail[run] = stop
        oracle = d["oracle"]
        if stop is None:
            if oracle is not None:
                missed += 1
            continue
        fired += 1
        saved += BUDGET - stop
        if oracle is None or stop < oracle:
            harm += 1              # stopped with no accepted model in hand
    return {"saved": saved, "harm": harm, "missed": missed, "fired": fired}, detail


def grid(runs, quantity):
    vals = sorted({v for d in runs.values() for v in d["series"][quantity].values()
                   if v is not None})
    if not vals:
        return []
    if len(vals) <= 40:
        return vals
    step = len(vals) / 40
    return [vals[min(int(i * step), len(vals) - 1)] for i in range(41)]


def main():
    runs = load()
    oracle_runs = {r for r, d in runs.items() if d["oracle"] is not None}
    print(f"{len(runs)} runs, {len(oracle_runs)} with an oracle iteration, "
          f"{len(runs) - len(oracle_runs)} without\n")

    results = []
    for quantity, direction in QUANTITIES:
        thresholds = grid(runs, quantity)
        for patience in PATIENCES:
            # leave one run out: tune the threshold on the other 19 runs, then
            # score the one held out. This depends on the quantity and the
            # patience only, so it is done once for the whole threshold sweep.
            loo_saved = loo_harm = 0
            for held in runs:
                rest = set(runs) - {held}
                best = None
                for t in thresholds:
                    sr, _ = score(runs, quantity, direction, t, patience, rest)
                    key = (sr["harm"], -sr["saved"])
                    if best is None or key < best[0]:
                        best = (key, t)
                sh, _ = score(runs, quantity, direction, best[1], patience, {held})
                loo_saved += sh["saved"]
                loo_harm += sh["harm"]
            for threshold in thresholds:
                s, detail = score(runs, quantity, direction, threshold, patience)
                results.append({"quantity": quantity, "direction": direction,
                                "threshold": threshold, "patience": patience,
                                **s, "loo_saved": loo_saved, "loo_harm": loo_harm,
                                "detail": detail})

    # a rule that stops a run before its model was found is not a candidate
    results.sort(key=lambda r: (r["harm"], r["loo_harm"], -r["loo_saved"], -r["saved"]))

    with open(OUT_SUMMARY, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=[k for k in results[0] if k != "detail"])
        w.writeheader()
        for r in results:
            w.writerow({k: v for k, v in r.items() if k != "detail"})

    with open(OUT_DETAIL, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["quantity", "threshold", "patience", "run", "algorithm",
                    "oracle", "stop", "difference"])
        for r in results[:20]:                 # the twenty best rules, per run
            for run in sorted(r["detail"]):
                stop, oracle = r["detail"][run], runs[run]["oracle"]
                w.writerow([r["quantity"], r["threshold"], r["patience"], run,
                            runs[run]["algorithm"],
                            "" if oracle is None else int(oracle),
                            "" if stop is None else stop,
                            "" if stop is None or oracle is None else int(stop - oracle)])

    print(f"{'quantity':<26}{'thr':>10}{'pat':>5}{'saved':>7}{'harm':>6}"
          f"{'missed':>8}{'LOO saved':>11}{'LOO harm':>10}")
    for r in results[:12]:
        print(f"{r['quantity']:<26}{r['threshold']:>10.4g}{r['patience']:>5}"
              f"{r['saved']:>7}{r['harm']:>6}{r['missed']:>8}"
              f"{r['loo_saved']:>11}{r['loo_harm']:>10}")
    print(f"\n{OUT_SUMMARY} and {OUT_DETAIL} written")


if __name__ == "__main__":
    main()
