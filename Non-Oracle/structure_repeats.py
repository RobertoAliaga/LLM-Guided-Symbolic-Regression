"""Third criterion: does the leading candidate keep its structure from one
iteration to the next? Numeric constants are replaced by k1, k2, ... so that a
model that was merely refitted counts as the same structure, and the result is
written both as a readable listing, to be checked by eye, and as a CSV that
merges with the output of evaluate_criteria.py on run and iteration.

    python structure_repeats.py
"""
import csv, json, re
import sympy as sp

MODELS_JSON = "top2_models.json"
OUT_TXT = "structure_repeats.txt"
OUT_CSV = "structure_repeats.csv"


def as_expression(model):
    if "expression" in model:
        return model["expression"]
    eq = model["equation"]
    for i, v in reversed(list(enumerate(model["parameters"], start=1))):
        eq = re.sub(rf'\bk{i}\b', f'({v!r})', eq)
    return eq


def skeleton(expr_str, loose=False):
    """The expression with every fitted constant replaced by k1, k2, ...

    Strict keeps the exponents as they are, so B**2.0 and B**1.98 read as two
    structures. Loose also abstracts every non-integer exponent, so those two
    read as one, and so do sqrt(A) and A**(0.5), which sympy prints apart."""
    try:
        expr = sp.sympify(expr_str, rational=False)
    except Exception:
        return None
    n = [0]

    def walk(x):
        if isinstance(x, sp.Pow):
            exp = x.exp
            if loose and not exp.is_Integer:
                n[0] += 1
                exp = sp.Symbol(f"k{n[0]}")
            return sp.Pow(walk(x.base), exp, evaluate=False)
        if x.is_Number:
            n[0] += 1
            return sp.Symbol(f"k{n[0]}")
        if x.args:
            return x.func(*[walk(a) for a in x.args])
        return x

    try:
        out = str(walk(expr))
    except Exception:
        return None
    # renumber by order of appearance, so that two identical structures match
    # whatever order sympy happened to traverse their terms in
    order, seen = [], set()
    for name in re.findall(r'\bk\d+\b', out):
        if name not in seen:
            seen.add(name); order.append(name)
    for i, name in enumerate(order, 1):
        out = re.sub(rf'\b{name}\b', f'K{i}', out)
    return out.replace("K", "k")


def main():
    doc = json.load(open(MODELS_JSON))
    rows, lines = [], [
        "# Structure of the leading candidate at each iteration, theoretical",
        "# surface-catalysed reaction. Fitted constants are shown as k1, k2, ...,",
        "# so two lines that read alike are the same structure refitted. REPEATED",
        "# marks an iteration whose leading structure already appeared in the one",
        "# before it, as the leading candidate or as the second. The loose line",
        "# below it abstracts the exponents too, which catches a structure that",
        "# was refitted rather than replaced; LOOSE marks a repeat seen only there.", ""]

    for r in doc["runs"]:
        conv = r["converged_at_iteration"]
        head = (f"converged at iteration {conv}" if conv
                else "did not converge within the budget")
        lines += [f"# ===== Run {r['run']:03d} -- {r['algorithm']} -- {head} =====", ""]
        previous, earlier = ([], []), set()
        for p in r["iteration_pairs"]:
            exprs = [as_expression(m) for m in p["models"]]
            skels = [skeleton(e) or "<unparsed>" for e in exprs]
            loose = [skeleton(e, loose=True) or "<unparsed>" for e in exprs]
            repeated = skels[0] in previous[0]
            rep_loose = loose[0] in previous[1]
            seen_before = loose[0] in earlier
            at = ("oracle" if conv == p["iteration"] else "")
            mark = "REPEATED" if repeated else ("LOOSE   " if rep_loose else "        ")
            lines.append(f"  iteration {p['iteration']:>2}  {mark}  {at:<6}  {skels[0]}")
            lines.append(f"                        loose   {loose[0]}")
            for s in skels[1:]:
                lines.append(f"                        second  {s}")
            rows.append({"run": r["run"], "algorithm": r["algorithm"],
                         "converged_at_iteration": conv,
                         "iteration": p["iteration"],
                         "structure_repeated": int(repeated),
                         "structure_repeated_loose": int(rep_loose or repeated),
                         "structure_seen_before": int(seen_before),
                         "skeleton_rank1": skels[0],
                         "skeleton_rank1_loose": loose[0],
                         "skeleton_rank2": skels[1] if len(skels) > 1 else ""})
            previous = (skels, loose)
            earlier.update(loose)
        lines.append("")

    open(OUT_TXT, "w").write("\n".join(lines) + "\n")
    with open(OUT_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    rep = sum(r["structure_repeated"] for r in rows)
    repl = sum(r["structure_repeated_loose"] for r in rows)
    seen = sum(r["structure_seen_before"] for r in rows)
    bad = sum(r["skeleton_rank1"] == "<unparsed>" for r in rows)
    print(f"{len(rows)} iterations, {rep} repeated strictly, {repl} loosely, "
          f"{seen} seen in an earlier iteration"
          + (f", {bad} unparsed" if bad else ""))


if __name__ == "__main__":
    main()
