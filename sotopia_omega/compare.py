"""Compare rows scenario by scenario (decision O15: one seed, paired).

    python compare.py --runs untrained student_raw student_dsi --baseline untrained

Each name is a run folder under runs/step4_evaluate/ (or runs/step3_validate/, or a path).
A run that holds several rows (step 3) contributes all of them. For every row against the
baseline row, on the scenarios both played:

    mean difference in Pass Rate, with a bootstrap 95% interval over scenarios
    scenarios won / tied / lost, and the two-sided sign test on the wins and losses
    the same for Solved, for the facts needed on the record (IA) and for InfoMgmt

Writes runs/compare/<name>/comparison.json, comparison.txt, comparison.png.

The two comparisons that matter:
    student_dsi  against  untrained     did training on the corpus help at all
    student_dsi  against  student_raw   did the INJECTION help, beyond training on
                                        filtered self-play of the same expert

Rows of step 4 are all called by their arm ("student", "untrained", "teacher"), so several
student runs are compared with --by run, where a row is a run folder:

    python compare.py --by run --runs untrained student_raw student_dsi --baseline untrained
"""
import argparse
import json
import math
import os
import random

import config
import runlog

METRICS = {
    "pass_rate": lambda r: r["summary"]["checks_frac"],
    "solved": lambda r: float(r["summary"]["success"]),
    "ia": lambda r: r["info"]["ia"],
    "infomgmt": lambda r: r["info"]["infomgmt"],
}


def sign_test(wins, losses):
    """Two-sided exact binomial p-value for wins vs losses (ties left out)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired(base, other, metric, n_boot=2000, seed=0):
    """`other` minus `base` on the scenarios both played. Lists of meeting records."""
    by_uid = {r["uid"]: r for r in base}
    diffs = []
    for r in other:
        b = by_uid.get(r["uid"])
        if b is None:
            continue
        x, y = metric(b), metric(r)
        if x is not None and y is not None:
            diffs.append(y - x)
    n = len(diffs)
    if not n:
        return {"n": 0}
    mean = sum(diffs) / n
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(diffs) for _ in range(n)) / n for _ in range(n_boot))
    wins = sum(d > 1e-12 for d in diffs)
    losses = sum(d < -1e-12 for d in diffs)
    return {"n": n, "mean_difference": round(mean, 4),
            "ci95": [round(boots[int(0.025 * n_boot)], 4),
                     round(boots[min(n_boot - 1, int(0.975 * n_boot))], 4)],
            "won": wins, "tied": n - wins - losses, "lost": losses,
            "sign_test_p": round(sign_test(wins, losses), 4)}


def table(by_arm, baseline, n_boot=2000, seed=0):
    """{arm: {metric: paired(...)}} for every arm other than the baseline."""
    return {arm: {name: paired(by_arm[baseline], records, fn, n_boot, seed)
                  for name, fn in METRICS.items()}
            for arm, records in by_arm.items() if arm != baseline}


def format_table(result, baseline):
    lines = ["each arm minus '%s', scenario by scenario" % baseline, ""]
    w = max([16] + [len(a) + 2 for a in result])
    row = "%%-%ds" % w
    head = row % "arm" + "%-11s%6s%10s%20s%16s%9s" % ("metric", "n", "diff", "95% interval",
                                                       "won/tied/lost", "sign p")
    lines += [head, "-" * len(head)]
    for arm, metrics in result.items():
        for name, p in metrics.items():
            if not p.get("n"):
                continue
            lines.append(row % arm + "%-11s%6d%+10.4f%20s%16s%9.4f" % (
                name, p["n"], p["mean_difference"],
                "[%+.4f, %+.4f]" % tuple(p["ci95"]),
                "%d/%d/%d" % (p["won"], p["tied"], p["lost"]), p["sign_test_p"]))
        lines.append("")
    return "\n".join(lines)


def _find(name):
    if os.path.isdir(name):
        return name
    for step in (config.STEP4, config.STEP1, config.STEP2, config.STEP3):
        path = os.path.join(config.HERE, "runs", step, name)
        if os.path.exists(os.path.join(path, "conversations.json")):
            return path
    raise SystemExit("no finished run called %r under runs/" % name)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--baseline", default="untrained", help="the row every other row "
                                                            "is compared with")
    ap.add_argument("--by", default="run", choices=["arm", "run"],
                    help="arm: rows are arms. run: rows are run folders, and --baseline is "
                         "a run's name - for two runs of the SAME arm (two seeds, --who all "
                         "against --who chair, ...)")
    ap.add_argument("--name", default="comparison")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    by_arm, sources = {}, {}
    for name in args.runs:
        path = _find(name)
        with open(os.path.join(path, "conversations.json"), encoding="utf-8") as f:
            for r in json.load(f):
                label = r["arm"] if args.by == "arm" else os.path.basename(path)
                if label in sources and sources[label] != path:
                    raise SystemExit("arm %r is in two of the runs (%s and %s); use --by "
                                     "run to compare runs instead of arms"
                                     % (label, sources[label], path))
                by_arm.setdefault(label, []).append(r)
        for label in by_arm:
            sources.setdefault(label, path)
    if args.baseline not in by_arm:
        raise SystemExit("none of the runs holds the baseline arm %r (arms found: %s)"
                         % (args.baseline, ", ".join(by_arm)))
    result = table(by_arm, args.baseline, args.bootstrap, args.seed)
    text = format_table(result, args.baseline)
    out = os.path.join(config.HERE, "runs", "compare", args.name)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "comparison.json"), "w", encoding="utf-8") as f:
        json.dump({"baseline": args.baseline, "runs": sources,
                   "n_by_arm": {a: len(r) for a, r in by_arm.items()},
                   "comparison": result}, f, indent=1)
    with open(os.path.join(out, "comparison.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    labels = list(result)
    runlog.plot_bars(os.path.join(out, "comparison.png"),
                     "Each arm minus '%s' (mean paired difference)" % args.baseline,
                     "difference", labels,
                     {m: [result[a][m].get("mean_difference") for a in labels]
                      for m in METRICS})
    print(text)
    print("-> %s" % out)


if __name__ == "__main__":
    main()
