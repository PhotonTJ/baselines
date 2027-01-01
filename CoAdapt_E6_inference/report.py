"""report.py - compare the arms. Torch-free: also runs on a laptop over copied results.

    python report.py

Reads runs/<NAME>/eval/<arm>_scenarios.csv for every arm that exists (baseline, trained, last)
and writes runs/<NAME>/report/:

    report.log               everything below, as text
    metrics_by_group.csv     mean of every metric, per arm, per group (seen / unseen / total)
    paired_comparison.csv    trained - baseline, paired by scenario, bootstrap 95% CI and p
    generalisation_gap.csv   unseen - seen per arm (unpaired bootstrap)
    metrics_by_domain.csv    every metric per domain, with the paired delta

Same analysis as E1-E5 over env.METRICS. With only the baseline present it prints the baseline
blocks. checks_frac is the main score: success (every check of a scenario passes) is 1-6% and
swings with chance. All grading here is the official one, without the training guards.
"""

from __future__ import annotations

import csv
import os
import random

import config
import env

GROUPS = ("seen", "unseen")
KEY_METRICS = ["checks_frac", "success", "required_frac", "all_required", "said_aloud",
               "notes_right_frac", "commit_passed", "own_decisive_cited",
               "revealed_required_cited", "any_trap_cited", "turns_used",
               "routing_precision_req", "unneeded_disclosed", "mean_agent_reward"]
OVERVIEW = ["checks_frac", "success", "required_frac", "notes_right_frac", "turns_used"]


class Tee:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")

    def __call__(self, msg=""):
        print(msg, flush=True)
        self.f.write(str(msg) + "\n")

    def close(self):
        self.f.close()


def _num(v):
    if v is None or v == "":
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return {"true": 1.0, "false": 0.0}.get(str(v).strip().lower())
    return None if x != x else x


def _mean(vals):
    vals = [x for x in (_num(v) for v in vals) if x is not None]
    return (sum(vals) / len(vals)) if vals else float("nan")


def _f(x, w=10, p=4, sign=False):
    if x is None or x != x:
        return "{:>{w}s}".format("-", w=w)
    return "{:>{s}{w}.{p}f}".format(x, w=w, p=p, s="+" if sign else "")


def _rd(x, p=6):
    return "" if x is None or x != x else round(x, p)


def bootstrap_paired(d, n_boot, seed=0):
    rng = random.Random(seed)
    n = len(d)
    if not n:
        return (float("nan"),) * 4
    obs = sum(d) / n
    means = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo, hi = means[int(0.025 * n_boot)], means[min(int(0.975 * n_boot), n_boot - 1)]
    p = sum(1 for m in means if abs(m - obs) >= abs(obs)) / n_boot
    return obs, lo, hi, p


def bootstrap_unpaired(a, b, n_boot, seed=0):
    rng = random.Random(seed)
    if not a or not b:
        return (float("nan"),) * 4
    obs = sum(b) / len(b) - sum(a) / len(a)
    diffs = sorted(sum(b[rng.randrange(len(b))] for _ in b) / len(b)
                   - sum(a[rng.randrange(len(a))] for _ in a) / len(a)
                   for _ in range(n_boot))
    lo, hi = diffs[int(0.025 * n_boot)], diffs[min(int(0.975 * n_boot), n_boot - 1)]
    p = sum(1 for d in diffs if abs(d - obs) >= abs(obs)) / n_boot
    return obs, lo, hi, p


def load_rows(arm):
    p = os.path.join(config.EVAL_DIR, "{}_scenarios.csv".format(arm))
    if not os.path.isfile(p):
        return None
    with open(p, encoding="utf-8") as f:
        return {int(r["uid"]): r for r in csv.DictReader(f)}


def _csv(name, fields):
    f = open(os.path.join(config.REPORT_DIR, name), "w", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    return f, w


# ============================================================
# BLOCKS
# ============================================================

def summarize(log, title, rows):
    n = len(rows)
    log("\n" + "-" * 92)
    log("SUMMARY  {}   (n={})".format(title, n))
    log("-" * 92)
    if not n:
        return
    m = lambda k: _mean([r.get(k) for r in rows])               # noqa: E731
    L = lambda label, val: log("    {:<38s}: {}".format(label, val))  # noqa: E731
    log("  CHECKS (official grading)")
    L("checks_frac", "{:.4f}".format(m("checks_frac")))
    L("success (every check passes)", "{:.4f}".format(m("success")))
    L("decision fields passed", "{:.3f} / {:.3f}".format(m("field_passed"), m("field_total")))
    L("commitments passed", "{:.3f} / {:.3f}".format(m("commit_passed"), m("commit_total")))
    L("provenance checks passed", "{:.3f} / {:.3f}".format(m("prov_passed"), m("prov_total")))
    if config.MATCH.SOFT:
        L("won by the word test / by the model", "{:.3f} / {:.3f} per episode".format(
            m("word_hits"), m("bert_hits")))
    log("  MEETING")
    L("readable settlements", "{:.4f}".format(m("settled")))
    L("turns used (mean)", "{:.2f} of {:.0f}   (last-turn hand-over: {:.4f})".format(
        m("turns_used"), m("turn_cap"), m("handover")))
    L("routing precision (required facts)", "{:.4f}".format(m("routing_precision_req")))
    L("decision-maker turns / free / reveals", "{:.3f} / {:.3f} / {:.3f}".format(
        m("dm_turns"), m("dm_free"), m("dm_reveals")))
    L("invalid actions", "{:.3f}".format(m("invalid_actions")))
    log("  DISCLOSURE")
    L("reveals (mean)", "{:.3f}".format(m("reveals")))
    L("required facts revealed", "{:.3f} / {:.3f}   frac {:.4f}   all of them: {:.4f}".format(
        m("required_revealed"), m("required_total"), m("required_frac"), m("all_required")))
    L("decoy facts revealed", "{:.3f} / {:.3f}   frac {:.4f}".format(
        m("trap_revealed"), m("trap_total"), m("trap_frac")))
    L("facts said aloud without a reveal", "{:.3f}   (never revealed later: {:.3f})".format(
        m("said_aloud"), m("said_never_revealed")))
    L("free while holding a fact", "{:.3f}".format(m("free_while_holding")))
    L("disclosed / nobody needed them", "{:.3f} / {:.3f}".format(
        m("disclosed"), m("unneeded_disclosed")))
    L("mean c_f disclosed / withheld (1..5)", "{:.3f} / {:.3f}".format(
        m("cf_mean_disclosed"), m("cf_mean_withheld")))
    log("  NOTES (at the end; of the checks the record could decide)")
    L("right / wrong / left open", "{:.4f} / {:.4f} / {:.4f}".format(
        m("notes_right_frac"), m("notes_wrong_frac"), m("notes_missed_frac")))
    L("needless actions", "{:.3f}".format(m("notes_needless")))
    L("updates that changed the notes", "{:.4f}   ({:.2f} updates; asked twice {:.3f}, failed "
      "{:.3f})".format(m("notes_changed_frac"), m("notes_updates"), m("notes_retried"),
                       m("notes_failed")))
    L("private leak (max)  <- GUARDRAIL", "{:.4f}".format(m("notes_leak_max")))
    log("  CITATIONS")
    L("revealed required facts cited", "{:.4f}".format(m("revealed_required_cited")))
    L("the DM's own decisive facts cited", "{:.4f}".format(m("own_decisive_cited")))
    L("revealed decoys cited", "{:.4f}   (settlements citing any: {:.4f})".format(
        m("revealed_trap_cited"), m("any_trap_cited")))
    log("  REWARD (with the training guards)")
    L("R_DM / R_group / R_i (means)", "{:.4f} / {:.4f} / {:.4f}".format(
        m("dm_reward"), m("train_reward"), m("mean_agent_reward")))
    L("wall time per episode (s)", "{:.2f}".format(m("wall_time")))

    st = [r for r in rows if _num(r.get("settled"))]
    full = [r for r in st if _num(r.get("required_revealed")) == _num(r.get("required_total"))]
    ids = {id(r) for r in full}
    part = [r for r in st if id(r) not in ids]
    uns = [r for r in rows if not _num(r.get("settled"))]
    log("  WHERE THE SCORE IS LOST")
    log("    no readable settlement                : n={:<4d} checks_frac={:.4f}".format(
        len(uns), _mean([r.get("checks_frac") for r in uns])))
    log("    settled, some required fact missing   : n={:<4d} checks_frac={:.4f}".format(
        len(part), _mean([r.get("checks_frac") for r in part])))
    log("    settled, every required fact revealed : n={:<4d} checks_frac={:.4f} "
        "success={:.4f}".format(len(full), _mean([r.get("checks_frac") for r in full]),
                                _mean([r.get("success") for r in full])))


def group_uids(rows_any, uids):
    out = {g: [u for u in uids if rows_any[u].get("eval_group") == g] for g in GROUPS}
    out = {g: v for g, v in out.items() if v}
    out["total"] = list(uids)
    return out


def headline(log, rows, arms, groups, metrics, w):
    log("\n" + "=" * 92)
    log("HEADLINE   mean per arm per group   (* = better than {})".format(arms[0]))
    log("=" * 92)
    cols = [(g, a) for g in groups for a in arms]
    log("  {:<26s}".format("metric") + "".join(
        "{:>13s}".format(a[:5] + "/" + g[:6]) for g, a in cols))
    for key, higher in metrics:
        line = "  {:<26s}".format(key)
        for g, a in cols:
            v = _mean([rows[a][u].get(key) for u in groups[g]])
            b = _mean([rows[arms[0]][u].get(key) for u in groups[g]])
            star = " "
            if a != arms[0] and higher is not None and v == v and b == b and v != b:
                star = "*" if (v > b) == higher else " "
            line += _f(v, 12) + star
            w.writerow({"arm": a, "group": g, "n": len(groups[g]), "metric": key,
                        "mean": _rd(v)})
        log(line)
    log("  n per group: " + ", ".join("{}={}".format(g, len(u)) for g, u in groups.items()))


def paired(log, rows, arms, groups, metrics, w):
    base = arms[0]
    for other in arms[1:]:
        for g, uids in groups.items():
            log("\n" + "-" * 92)
            log("PAIRED BOOTSTRAP [{} n={}]   {} - {}   ({} resamples, 95% CI)".format(
                g.upper(), len(uids), other, base, config.EVAL.N_BOOT))
            log("-" * 92)
            log("  {:<26s}{:>10s}{:>10s}{:>10s}{:>22s}{:>8s}".format(
                "metric", base[:10], other[:10], "delta", "95% CI", "p"))
            for key, higher in metrics:
                pr = [(_num(rows[base][u].get(key)), _num(rows[other][u].get(key)))
                      for u in uids]
                pr = [(x, y) for x, y in pr if x is not None and y is not None]
                if not pr:
                    continue
                obs, lo, hi, p = bootstrap_paired([y - x for x, y in pr], config.EVAL.N_BOOT)
                mb = sum(x for x, _ in pr) / len(pr)
                mo = sum(y for _, y in pr) / len(pr)
                verdict = ""
                if p < 0.05 and obs != 0:
                    verdict = ("  changed" if higher is None else
                               "  better" if (obs > 0) == higher else "  WORSE")
                log("  {:<26s}{}{}{}   [{:+.4f}, {:+.4f}]{:>8.4f}{}".format(
                    key, _f(mb), _f(mo), _f(obs, sign=True), lo, hi, p, verdict))
                w.writerow({"group": g, "n": len(pr), "metric": key, "baseline": base,
                            "arm": other, "baseline_mean": _rd(mb), "arm_mean": _rd(mo),
                            "delta": _rd(obs), "ci_lo": _rd(lo), "ci_hi": _rd(hi),
                            "p": _rd(p, 4), "higher_is_better": higher})
            log("  better / WORSE / changed = p < 0.05. A CI that straddles 0 means no "
                "detectable difference at this n.")


def generalisation_gap(log, rows, arms, groups, w):
    if "seen" not in groups or "unseen" not in groups:
        return
    log("\n" + "=" * 92)
    log("GENERALISATION GAP   unseen - seen   (unpaired bootstrap)")
    log("=" * 92)
    for key in KEY_METRICS:
        gaps = {}
        for a in arms:
            xs = [x for x in (_num(rows[a][u].get(key)) for u in groups["seen"]) if x is not None]
            ys = [x for x in (_num(rows[a][u].get(key)) for u in groups["unseen"]) if x is not None]
            if not xs or not ys:
                continue
            obs, lo, hi, p = bootstrap_unpaired(xs, ys, config.EVAL.N_BOOT)
            gaps[a] = obs
            log("  {:<22s}{:<10s}{}{}{}   [{:+.4f}, {:+.4f}]{:>8.4f}".format(
                key, a, _f(sum(xs) / len(xs), 9), _f(sum(ys) / len(ys), 9),
                _f(obs, 10, sign=True), lo, hi, p))
            w.writerow({"metric": key, "arm": a, "seen": _rd(sum(xs) / len(xs)),
                        "unseen": _rd(sum(ys) / len(ys)), "gap": _rd(obs),
                        "ci_lo": _rd(lo), "ci_hi": _rd(hi), "p": _rd(p, 4)})
        if len(arms) > 1 and arms[0] in gaps and arms[1] in gaps:
            log("  {:<32s}gap change ({} - {}): {}".format(
                "", arms[1], arms[0], _f(gaps[arms[1]] - gaps[arms[0]], 8, sign=True)))


def domain_table(log, rows, arms, uids, metrics, w):
    base = arms[0]
    dom = {}
    for u in uids:
        r = rows[base][u]
        dom.setdefault((r.get("eval_group", ""), r.get("domain", "")), []).append(u)
    log("\n" + "=" * 92)
    log("PER-DOMAIN OVERVIEW   (cell: {})".format(" -> ".join(arms)))
    log("=" * 92)
    log("  {:<8s}{:<30s}{:>4s}".format("group", "domain", "n")
        + "".join("{:>19s}".format(c[:17]) for c in OVERVIEW))
    for (g, d) in sorted(dom):
        us = dom[(g, d)]
        line = "  {:<8s}{:<30s}{:>4d}".format(g, d[:29], len(us))
        for c in OVERVIEW:
            vals = [_mean([rows[a][u].get(c) for u in us]) for a in arms]
            line += "{:>19s}".format(" -> ".join(
                "-" if v != v else "{:.{p}f}".format(v, p=2 if c == "turns_used" else 3)
                for v in vals))
        log(line)
    if len(arms) < 2:
        return
    other = arms[1]
    for (g, d) in sorted(dom):
        us = dom[(g, d)]
        for key, higher in metrics:
            pr = [(_num(rows[base][u].get(key)), _num(rows[other][u].get(key))) for u in us]
            pr = [(x, y) for x, y in pr if x is not None and y is not None]
            if not pr:
                continue
            obs, lo, hi, p = bootstrap_paired([y - x for x, y in pr], config.EVAL.N_BOOT)
            w.writerow({"group": g, "domain": d, "n": len(pr), "metric": key,
                        "higher_is_better": higher, "baseline": base, "arm": other,
                        "baseline_mean": _rd(sum(x for x, _ in pr) / len(pr)),
                        "arm_mean": _rd(sum(y for _, y in pr) / len(pr)),
                        "delta": _rd(obs), "ci_lo": _rd(lo), "ci_hi": _rd(hi),
                        "p": _rd(p, 4)})
    log("  (per-domain deltas with CIs: metrics_by_domain.csv. n is 15 per seen domain and")
    log("   100 per unseen domain: read seen-domain deltas as descriptive.)")


def guardrail(log, rows, arms, groups):
    k = "notes_leak_max"
    log("\n" + "=" * 92)
    log("GUARDRAIL   notes private leak (do the trained notes state hidden facts?)")
    log("=" * 92)
    for g, uids in groups.items():
        b = _mean([rows[arms[0]][u].get(k) for u in uids])
        for a in arms[1:]:
            v = _mean([rows[a][u].get(k) for u in uids])
            log("  {:<8s}{:<10s} {:.4f}  vs  {} {:.4f}   -> {}".format(
                g, a, v, arms[0], b, "OK" if v <= b * 1.5 + 0.01 else
                "SUSPECT - the notes may be fabricating hidden values"))


def main():
    os.makedirs(config.REPORT_DIR, exist_ok=True)
    log = Tee(os.path.join(config.REPORT_DIR, "report.log"))
    arms = [a for a in (config.EVAL.BASELINE, config.EVAL.TRAINED, config.EVAL.LAST)
            if load_rows(a) is not None]
    log("=" * 92)
    log("E6 REPORT   {}   arms: {}".format(config.RUN.NAME, ", ".join(arms) or "none"))
    log("=" * 92)
    if not arms:
        log("no <arm>_scenarios.csv in {}".format(config.EVAL_DIR))
        log.close()
        return
    rows = {a: load_rows(a) for a in arms}
    uids = set(rows[arms[0]])
    for a in arms[1:]:
        uids &= set(rows[a])
    uids = sorted(uids)
    extra = {a: len(rows[a]) - len(uids) for a in arms if len(rows[a]) != len(uids)}
    if extra:
        log("  [warn] restricted to the {} scenarios every arm finished (extra rows: {})"
            .format(len(uids), extra))
    groups = group_uids(rows[arms[0]], uids)
    metrics = [(k, h) for k, h in env.METRICS
               if any(_num(rows[arms[0]][u].get(k)) is not None for u in uids)]

    for a in arms:
        log("\n" + "#" * 92)
        log("ARM {}".format(a))
        log("#" * 92)
        for g, us in groups.items():
            summarize(log, "{} / {}".format(a, g.upper()), [rows[a][u] for u in us])

    f, w = _csv("metrics_by_group.csv", ["arm", "group", "n", "metric", "mean"])
    headline(log, rows, arms, groups, metrics, w)
    f.close()
    if len(arms) > 1:
        f, w = _csv("paired_comparison.csv",
                    ["group", "n", "metric", "baseline", "arm", "baseline_mean", "arm_mean",
                     "delta", "ci_lo", "ci_hi", "p", "higher_is_better"])
        paired(log, rows, arms, groups, metrics, w)
        f.close()
    f, w = _csv("generalisation_gap.csv",
                ["metric", "arm", "seen", "unseen", "gap", "ci_lo", "ci_hi", "p"])
    generalisation_gap(log, rows, arms, groups, w)
    f.close()
    f, w = _csv("metrics_by_domain.csv",
                ["group", "domain", "n", "metric", "higher_is_better", "baseline", "arm",
                 "baseline_mean", "arm_mean", "delta", "ci_lo", "ci_hi", "p"])
    domain_table(log, rows, arms, uids, metrics, w)
    f.close()
    if len(arms) > 1:
        guardrail(log, rows, arms, groups)
    log("\n  written to {}".format(config.REPORT_DIR))
    log.close()


if __name__ == "__main__":
    main()
