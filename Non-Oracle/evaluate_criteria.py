"""Post-hoc evaluation of non-oracle stopping criteria on the theoretical
surface-catalysed case. For every run and every iteration it computes

  * mbdoe_diff: the MBDoE discrimination value between the two leading
    candidates, that is the maximum squared difference that the optimal next
    experiment could produce between them;
  * mbdoe_vs_previous: the same value between the leading candidate and the
    leading candidate of the previous iteration, which measures whether the
    search has settled even when the expression was rewritten;
  * r2_<regime> and rmse_<regime>: the fit of the leading candidate on each
    validation regime, per species and averaged over the three. The root mean
    squared error is the one to compare against the measurement noise, whose
    standard deviation this script also reports: once the error of a model
    reaches that floor, no further iteration can improve the fit, which is a
    threshold taken from the data rather than tuned on the runs.

The integration, the design objective and its optimiser all come from MBDoE.py,
which stays the single source of truth for tolerances and settings. Results are
written row by row, so an interrupted run resumes where it stopped: rows already
in the CSV are skipped.

    python evaluate_criteria.py                 # everything
    python evaluate_criteria.py --jobs 8        # in parallel
    python evaluate_criteria.py --runs 81 82    # a subset
    python evaluate_criteria.py --multistart 5  # cheaper, coarser MBDoE value
    python evaluate_criteria.py --multistart-previous 10   # cheaper diagnostic
    python evaluate_criteria.py --no-mbdoe --out r2_results.csv   # the fit only

Write a --no-mbdoe pass to a file of its own: the resume logic skips rows that
are already in the output, so rows written without the design values would keep
a later full pass from ever filling them in.
"""
import argparse, csv, json, os, re
import numpy as np

MBDOE_FILE = "MBDoE.py"
MODELS_JSON = "top2_models.json"
OUT_CSV = "criteria_results.csv"

VALIDATION = {                      # the four regimes, as handed over
    "inside":    "validation_inside.npz",
    "border":    "validation_border.npz",
    "outside":   "validation_outside.npz",
    "outside50": "validation_outside50.npz",
}
N_VAL_EXP = 30                      # experiments per regime
T_VAL = np.linspace(0, 10, 30)      # validation grid; checked against the data
SPECIES = ("A", "B", "C")
NOISY = True                        # measure on exp_i; False uses no_noise_exp_i


def load_mbdoe(path=MBDOE_FILE):
    """Bring in the functions and settings of MBDoE.py. The driver at the foot
    of that file is cut off first, since it runs on a sym_model_1 that only
    exists once a pair has been uncommented by hand."""
    src = open(path, encoding="utf-8").read()
    cut = src.find("start_time = perf_counter()")
    ns = {}
    exec(compile(src[:cut] if cut > 0 else src, path, "exec"), ns)
    missing = [n for n in ("compile_rate_func", "SR_model", "MBDoE", "Opt_Rout",
                           "multistart", "number_parameters", "lower_bound",
                           "upper_bound", "time") if n not in ns]
    if missing:
        raise SystemExit(f"{path} does not define: {', '.join(missing)}")
    return ns


M = load_mbdoe()
VAL = None


def as_expression(model):
    """A model as an evaluable string. Structures proposed by the language
    model are stored as an equation in k1, k2, ... plus its fitted values."""
    if "expression" in model:
        return model["expression"]
    eq = model["equation"]
    for i, v in reversed(list(enumerate(model["parameters"], start=1))):
        eq = re.sub(rf'\bk{i}\b', f'({v!r})', eq)
    if re.search(r'\bk\d+\b', eq):
        raise ValueError(f"unresolved parameter in {eq}")
    return eq


def discrimination(expr_1, expr_2, multistart, seed):
    """Maximum squared difference the optimal next experiment could produce."""
    np.random.seed(seed)            # Opt_Rout draws its starts from the global
    val, ic = M["Opt_Rout"](multistart, M["number_parameters"],
                            M["lower_bound"], M["upper_bound"], M["MBDoE"],
                            M["time"], [expr_1], [expr_2])
    return -float(val[0]), [float(v) for v in ic]


def load_validation():
    sets = {}
    for name, fname in VALIDATION.items():
        d = np.load(fname)
        key = "exp_{}" if NOISY else "no_noise_exp_{}"
        ics = [d[f"ic_val_ic_{i}"] for i in range(1, N_VAL_EXP + 1)]
        obs = [d[key.format(i)] for i in range(1, N_VAL_EXP + 1)]
        assert all(o.shape == (3, len(T_VAL)) for o in obs), name
        sets[name] = (ics, obs)
    return sets


def fit_on_set(rate_func, ics, obs):
    """R^2 and RMSE per species, pooled over the experiments of one regime."""
    res, tot, n = np.zeros(3), np.zeros(3), 0
    mean = np.mean(np.stack(obs), axis=(0, 2))      # one mean per species
    for z0, y in zip(ics, obs):
        sim = M["SR_model"](z0, rate_func, [0, T_VAL[-1]], T_VAL)
        if sim is None or not np.all(np.isfinite(sim)):
            return [float("nan")] * 3, [float("nan")] * 3
        res += np.sum((y - sim) ** 2, axis=1)
        tot += np.sum((y - mean[:, None]) ** 2, axis=1)
        n += y.shape[1]
    return list(1 - res / tot), list(np.sqrt(res / n))


def noise_floor():
    """The standard deviation of the measurement noise, per regime and species,
    from the clean series the validation files carry beside the noisy one."""
    out = {}
    for name, fname in VALIDATION.items():
        d = np.load(fname)
        r = np.concatenate([d[f"exp_{i}"] - d[f"no_noise_exp_{i}"]
                            for i in range(1, N_VAL_EXP + 1)], axis=1)
        out[name] = list(r.std(axis=1))
    return out


def evaluate(task):
    run, alg, conv, it, models, previous, multistart, ms_prev, no_mbdoe = task
    row = {"run": run, "algorithm": alg, "converged_at_iteration": conv,
           "iteration": it, "n_models": len(models),
           "source_rank1": models[0]["source"], "mbdoe_diff": "",
           "mbdoe_vs_previous": ""}
    for k in "ABC":
        row[f"mbdoe_ic_{k}"] = ""

    if len(models) >= 2 and not no_mbdoe:   # discrimination within the pair
        try:
            v, ic = discrimination(as_expression(models[0]),
                                   as_expression(models[1]),
                                   multistart, 1000 * run + it)
            row["mbdoe_diff"] = v
            for k, x in zip("ABC", ic):
                row[f"mbdoe_ic_{k}"] = x
        except Exception as exc:            # never lose the rest of the row
            row["mbdoe_diff"] = f"error: {type(exc).__name__}"

    if previous is not None and not no_mbdoe:   # has the leader settled?
        try:
            v, _ = discrimination(as_expression(models[0]),
                                  as_expression(previous),
                                  ms_prev, 7 + 1000 * run + it)
            row["mbdoe_vs_previous"] = v
        except Exception as exc:
            row["mbdoe_vs_previous"] = f"error: {type(exc).__name__}"

    try:                                    # fit on the validation regimes
        f = M["compile_rate_func"]([as_expression(models[0])])
        for name, (ics, obs) in VAL.items():
            r2, rmse = fit_on_set(f, ics, obs)
            for s, v, e in zip(SPECIES, r2, rmse):
                row[f"r2_{name}_{s}"] = v
                row[f"rmse_{name}_{s}"] = e
            row[f"r2_{name}"] = float(np.mean(r2))
            row[f"rmse_{name}"] = float(np.mean(rmse))
    except Exception as exc:
        for name in VALIDATION:
            for s in SPECIES:
                row[f"r2_{name}_{s}"] = float("nan")
                row[f"rmse_{name}_{s}"] = float("nan")
            row[f"r2_{name}"] = f"error: {type(exc).__name__}"
            row[f"rmse_{name}"] = float("nan")

    return row


FIELDS = (["run", "algorithm", "converged_at_iteration", "iteration",
           "n_models", "source_rank1", "mbdoe_diff", "mbdoe_vs_previous"]
          + [f"mbdoe_ic_{k}" for k in "ABC"]
          + [c for n in VALIDATION for c in
             [f"r2_{n}"] + [f"r2_{n}_{s}" for s in SPECIES]
             + [f"rmse_{n}"] + [f"rmse_{n}_{s}" for s in SPECIES]])


def init_worker():
    global VAL
    VAL = load_validation()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--multistart", type=int, default=M["multistart"])
    p.add_argument("--multistart-previous", type=int, default=None,
                   help="multistarts for the comparison against the previous "
                        "iteration, which is a diagnostic rather than a design "
                        "to be carried out; defaults to --multistart")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--runs", type=int, nargs="*")
    p.add_argument("--out", default=OUT_CSV)
    p.add_argument("--no-mbdoe", action="store_true",
                   help="compute the validation fit only, leaving the two design "
                        "values empty; write it to an output file of its own")
    args = p.parse_args()

    init_worker()
    doc = json.load(open(MODELS_JSON))

    floor = noise_floor()
    print("measurement noise, one standard deviation per species:")
    for name, sd in floor.items():
        print("  " + name.ljust(10)
              + "  ".join(f"{s} {v:.4f}" for s, v in zip(SPECIES, sd)))
    print("  an RMSE at this level is as close as any model can get\n")

    done = set()
    if os.path.exists(args.out):
        with open(args.out) as fh:
            done = {(int(r["run"]), int(r["iteration"]))
                    for r in csv.DictReader(fh)}

    tasks = []
    for r in doc["runs"]:
        if args.runs is not None and r["run"] not in args.runs:
            continue
        pairs = r["iteration_pairs"]
        for j, pair in enumerate(pairs):
            if (r["run"], pair["iteration"]) in done:
                continue
            tasks.append((r["run"], r["algorithm"],
                          r["converged_at_iteration"], pair["iteration"],
                          pair["models"], pairs[j - 1]["models"][0] if j else None,
                          args.multistart,
                          args.multistart_previous or args.multistart,
                          args.no_mbdoe))
    print(f"{len(tasks)} iterations to evaluate, {len(done)} already done, "
          + ("the validation fit only" if args.no_mbdoe else
             f"{args.multistart} multistarts, "
             f"{args.multistart_previous or args.multistart} against the "
             f"previous iteration"), flush=True)

    new = not os.path.exists(args.out)
    with open(args.out, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()

        def emit(i, row):
            w.writerow(row); fh.flush()
            print(f"  {i}/{len(tasks)}  run {row['run']:03d} "
                  f"iteration {row['iteration']}", flush=True)

        if args.jobs > 1:
            from multiprocessing import Pool
            with Pool(args.jobs, initializer=init_worker) as pool:
                for i, row in enumerate(pool.imap_unordered(evaluate, tasks), 1):
                    emit(i, row)
        else:
            for i, t in enumerate(tasks, 1):
                emit(i, evaluate(t))


if __name__ == "__main__":
    main()