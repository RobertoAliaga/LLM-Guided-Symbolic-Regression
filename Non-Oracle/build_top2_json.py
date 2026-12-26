"""Collect the top-two candidate models of every iteration of the 20 runs of the
theoretical surface-catalysed reaction, for the post-hoc evaluation of a
non-oracle stopping criterion. Every one of these runs was carried out to the
full 12-iteration budget, so the trajectory is complete past convergence."""
import re, csv, json

RUN_MAPPING = "run_mapping.csv"   # the 120 case-study runs, Surf among them
MODEL = re.compile(r'^#\s*sym_model_(\d)\s*=\s*\["(.*)"\]\s*(.*)$')
RUNS = {int(x["run"]): x for x in csv.DictReader(open(RUN_MAPPING))
        if x["case_study"] == "Surf"}

pairs_of, run, pair = {}, None, None
for line in open("surface_catalysed_candidate_models.txt", encoding="utf-8"):
    t = line.strip()
    h = re.match(r'^#\s*Run (\d+) --', t)
    if h:
        run = int(h[1]); pairs_of[run] = []; pair = None
        continue
    m = MODEL.match(t)
    if m:
        rank, expr, tail = int(m[1]), m[2], m[3].strip()
        entry = {"rank": rank, "expression": expr,
                 "source": "LLM" if "#LLM" in tail else "SR"}
        note = tail.replace("#LLM", "").lstrip("# ").strip()
        if note:
            entry["note"] = note
        if rank == 1 or pair is None:
            pair = []; pairs_of[run].append(pair)
        pair.append(entry)

# iteration 12 produced no MBDoE experiment, so its models were logged apart
EXTRA = {}
for line in open("iteration12_models.txt", encoding="utf-8"):
    if line.startswith("#") or "\t" not in line:
        continue
    label, rank, form, params = line.rstrip("\n").split("\t")
    n, alg = re.match(r'Run (\d+) (With|Without) LLM', label).groups()
    if params.strip():          # structure proposed by the language model
        m = {"rank": int(rank), "equation": form.strip(),
             "parameters": json.loads(params), "source": "LLM"}
    else:                       # already fitted, from symbolic regression
        m = {"rank": int(rank), "expression": form.strip(), "source": "SR"}
    EXTRA.setdefault((n, alg), []).append(m)

runs = []
for r, ps in sorted(pairs_of.items()):
    x = RUNS[r]
    runs.append({"run": r, "algorithm": x["algorithm"],
                 "original_label": x["original_label"],
                 "converged_at_iteration": int(x["iterations"]) if x["converged"] == "Yes" else None,
                 "iterations_carried_out": 12,
                 "iteration_pairs": [{"iteration": i + 1, "models": p}
                                     for i, p in enumerate(ps)]})
    key = (x["original_label"].split()[0],
           "With" if x["algorithm"] == "DASyR-LLM" else "Without")
    if key in EXTRA:
        runs[-1]["iteration_pairs"].append(
            {"iteration": 12,
             "models": sorted(EXTRA[key], key=lambda m: m["rank"])})

json.dump({
    "case_study": "Theoretical surface-catalysed reaction",
    "description": "Top-two candidate models passed to the MBDoE step at each "
                   "iteration. Pair i was produced in iteration i and preceded "
                   "MBDoE experiment i. The models of iteration 12 fed no MBDoE "
                   "step, so they were logged apart and only the leading one of "
                   "each run is on record. "
                   "converged_at_iteration is null for the runs that did not "
                   "converge; the iterations after it are listed all the same, which "
                   "is what allows a stopping criterion to be replayed over the whole "
                   "trajectory. source is LLM when the expression was proposed by the "
                   "language model and SR when it came from symbolic regression.",
    "n_runs": len(runs),
    "n_pairs": sum(len(r["iteration_pairs"]) for r in runs),
    "runs": runs,
}, open("top2_models.json", "w"), indent=1)
print(len(runs), "runs,", sum(len(r["iteration_pairs"]) for r in runs), "pares,",
      sum(1 for r in runs for p in r["iteration_pairs"] for m in p["models"]
          if m["source"] == "LLM"), "del LLM")
