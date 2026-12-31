"""hb_report.py - the HiddenBench tables. No torch; also runs on a laptop over copied results.

    python hiddenbench/hb_report.py

Reads runs/<NAME>/hiddenbench/seed*/<arm>_episodes.jsonl, writes next to them:
    report.log           the tables below
    results.json         every number in them
    per_scenario.csv     one row per arm, seed and scenario

A scenario's value is its mean over the seeds, and the bootstrap resamples the 65 scenarios, so
more seeds never count as more scenarios.
"""

from __future__ import annotations

import csv
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import config
import hb_data
from report import _f, _mean, bootstrap_paired

# (key, label, higher is better)
ROWS = [
    ("accuracy", "accuracy: the decision-maker's settlement", True),
    ("post", "votes after the meeting, mean over participants", True),
    ("post_majority", "votes after the meeting, majority right", True),
    ("pre", "votes before the meeting", None),
    ("full", "votes with all facts, no meeting (ceiling)", True),
    ("gain", "gain from the meeting (after - before)", True),
    ("gap", "gap to the ceiling (with all facts - after)", False),
    ("revealed", "share of the hidden facts revealed", True),
    ("all_revealed", "the others' hidden facts all revealed", True),
    ("cited", "share of the hidden facts cited", True),
    ("success", "E6 success: right, all revealed and cited", True),
    ("turns", "turns used", None),
    ("readable", "readable settlements", True),
    ("no_option", "settled on no single option", False),
    ("votes_unread", "votes that name no single option", False),
]


def measures(ep):
    hb, sm = ep["hb"], ep["summary"]
    ok = lambda k: [float(v == hb["correct"]) for v in hb["votes"][k]]      # noqa: E731
    pre, post, full = ok("pre"), ok("post"), ok("full")
    votes = [v for k in hb["votes"].values() for v in k]
    m = {"accuracy": float(hb["answer"] == hb["correct"]),
         "pre": _mean(pre), "post": _mean(post), "full": _mean(full),
         "post_majority": float(sum(post) > len(post) / 2),
         "revealed": sm["reveals"] / sm["decisive_total"], "all_revealed": sm["all_required"],
         "cited": sm["decisive_cited_frac"], "success": sm["success"],
         "turns": sm["turns_used"], "readable": sm["settled"],
         "no_option": float(bool(sm["settled"]) and hb["answer"] is None),
         "votes_unread": sum(v is None for v in votes) / len(votes)}
    m["gain"], m["gap"] = m["post"] - m["pre"], m["full"] - m["post"]
    return m


def load(root):
    """{arm: {seed: {uid: episode}}}"""
    out = {}
    for p in sorted(glob.glob(os.path.join(root, "seed*", "*_episodes.jsonl"))):
        seed = int(re.search(r"seed(\d+)$", os.path.dirname(p)).group(1))
        arm = os.path.basename(p)[:-len("_episodes.jsonl")]
        if not os.path.isfile(p.replace("_episodes.jsonl", "_done.json")):
            print("  [warn] {} seed {} is not finished: left out".format(arm, seed))
            continue
        with open(p, encoding="utf-8") as f:
            out.setdefault(arm, {})[seed] = {e["uid"]: e for e in map(json.loads, f)}
    return out


def main():
    root = config.path("hiddenbench")
    data = load(root)
    arms = [a for a in (config.EVAL.BASELINE, config.EVAL.TRAINED, config.EVAL.LAST) if a in data]
    if not arms:
        print("nothing finished in {}".format(root))
        return
    # Compare arms on the seeds they all have.
    seeds = sorted(set.intersection(*(set(data[a]) for a in arms)))
    if not seeds:
        print("the arms {} have no finished seed in common".format(arms))
        return
    uids = sorted(set.intersection(*(set(data[a][s]) for a in arms for s in seeds)))
    lines = []

    def log(x=""):
        print(x)
        lines.append(x)

    per = {a: {u: [measures(data[a][s][u]) for s in seeds] for u in uids} for a in arms}
    val = {a: {k: {u: _mean([m[k] for m in per[a][u]]) for u in uids} for k, _, _ in ROWS}
           for a in arms}
    any_ep = data[arms[0]][seeds[0]]
    lit = [u for u in uids if any_ep[u]["scenario_id"] in hb_data.LITERATURE]
    groups = {"all": uids, "without the published studies": [u for u in uids if u not in lit],
              "published studies": lit}
    res = {"run": config.RUN.NAME, "seeds": seeds, "n_scenarios": len(uids), "arms": arms,
           "groups": {}}

    log("HIDDENBENCH (out of distribution)   {}   {} scenarios, seeds {}".format(
        config.RUN.NAME, len(uids), seeds))
    log("chance accuracy: {:.3f}".format(
        _mean([1 / len(any_ep[u]["hb"]["options"]) for u in uids])))
    for g, us in groups.items():
        if not us:
            continue
        log("\n{} (n={})".format(g.upper(), len(us)))
        log("  {:<50s}".format("") + "".join("{:>10s}".format(a) for a in arms)
            + ("{:>10s}{:>20s}{:>8s}".format("delta", "95% CI", "p") if len(arms) > 1 else ""))
        out = res["groups"][g] = {}
        for k, label, _ in ROWS:
            means = {a: _mean([val[a][k][u] for u in us]) for a in arms}
            line = "  {:<50s}".format(label) + "".join(_f(means[a], p=3) for a in arms)
            out[k] = {"mean": means}
            for other in arms[1:]:
                d, lo, hi, p = bootstrap_paired(
                    [val[other][k][u] - val[arms[0]][k][u] for u in us], config.EVAL.N_BOOT)
                out[k][other + "_minus_" + arms[0]] = {"delta": d, "ci": [lo, hi], "p": p}
                line += "{}  [{:+.3f}, {:+.3f}]{:>8.3f}".format(_f(d, p=3, sign=True), lo, hi, p)
            log(line)

    log("\nACCURACY PER SEED")
    res["accuracy_per_seed"] = {}
    for a in arms:
        acc = {s: _mean([measures(data[a][s][u])["accuracy"] for u in uids]) for s in seeds}
        res["accuracy_per_seed"][a] = acc
        log("  {:<10s}".format(a) + "".join("  seed {}: {:.3f}".format(s, v)
                                            for s, v in acc.items()))
    log("\nWHERE THE ANSWER IS LOST (meetings, all seeds)")
    res["by_disclosure"] = {}
    for a in arms:
        ms = [m for u in uids for m in per[a][u]]
        yes = [m["accuracy"] for m in ms if m["all_revealed"]]
        no = [m["accuracy"] for m in ms if not m["all_revealed"]]
        res["by_disclosure"][a] = {"all_revealed": [len(yes), _mean(yes) if yes else None],
                                   "some_missing": [len(no), _mean(no) if no else None]}
        log("  {:<10s} all of the others' facts revealed: n={:<4d} accuracy {}   some missing: "
            "n={:<4d} accuracy {}".format(a, len(yes), _f(_mean(yes), 5, 3), len(no),
                                          _f(_mean(no), 5, 3)))
    # C1 (inside E6's success) has to say the same as pick(); a difference is a grading problem.
    diff = [(a, s, u) for a in arms for s in seeds for u in uids
            if bool(data[a][s][u]["content_results"].get("C1"))
            != (data[a][s][u]["hb"]["answer"] == data[a][s][u]["hb"]["correct"])]
    res["grader_disagreements"] = [list(x) for x in diff]
    log("\ncheck C1 and the accuracy above disagree on {} of {} meetings{}".format(
        len(diff), len(arms) * len(seeds) * len(uids), ": " + str(diff[:5]) if diff else ""))

    with open(os.path.join(root, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    with open(os.path.join(root, "per_scenario.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["arm", "seed", "uid", "scenario_id", "correct", "answer"]
                   + [k for k, _, _ in ROWS])
        for a in arms:
            for i, s in enumerate(seeds):
                for u in uids:
                    e = data[a][s][u]
                    w.writerow([a, s, u, e["scenario_id"], e["hb"]["correct"], e["hb"]["answer"]]
                               + [per[a][u][i][k] for k, _, _ in ROWS])
    log("\nwritten to {}".format(root))
    with open(os.path.join(root, "report.log"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
