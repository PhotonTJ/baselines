"""Why do checks fail? Classifies every failed check of one arm by cause.

    python why_fail.py [arm]        (default: trained; text only, run in this folder)
"""
import json, re, sys, collections

import config

ARM = sys.argv[1] if len(sys.argv) > 1 else "trained"
scen = json.load(open(config.DATA.TEST_PATH, encoding="utf-8"))
scen = scen if isinstance(scen, list) else scen.get("scenarios", scen)
S = {s["uid"]: s for s in scen}
eps = [json.loads(l) for l in open(config.path("eval", ARM + "_episodes.jsonl"), encoding="utf-8")]

REQ = re.compile(r"'(PF\d+)' in revealed")
CITE = re.compile(r"'(PF\d+)' in (justification_fact_ids|credited_facts)")


def required(s):
    return {f for e in s["provenance_checks"].values() for f in REQ.findall(e)}


def flipped_by(s):
    m = collections.defaultdict(set)
    for d in s["decisive_facts"]:
        if isinstance(d, dict):
            for c in d.get("flips", []):
                m[c].add(d["fact_id"])
    return m


def analyse(group):
    n_checks = collections.Counter()
    fails = collections.Counter()
    for ep in group:
        s = S[ep["uid"]]
        dm = s["decision_maker"]
        rev = set(ep["revealed"])
        have = rev | {f for f, v in s["private_facts"].items() if v.get("owner") == dm}
        st = ep.get("settlement") or {}
        just = set(st.get("justification_fact_ids") or [])
        cred = set(st.get("credited_facts") or [])
        flips = flipped_by(s)
        for c, ok in ep["content_results"].items():
            expr = s["content_checks"][c]
            kind = "commitment" if "commitments" in expr else "field value"
            n_checks[kind] += 1
            if ok:
                continue
            need = flips.get(c, set())
            if need and not need <= have:
                fails[kind + ": fact never reached the DM"] += 1
            else:
                fails[kind + ": DM had the facts, wrote it wrong"] += 1
        for c, ok in ep["provenance_results"].items():
            expr = s["provenance_checks"][c]
            if "not any" in expr:
                n_checks["trap-avoid"] += 1
                if not ok:
                    fails["trap-avoid: DM cited a trap fact"] += 1
                continue
            n_checks["provenance"] += 1
            if ok:
                continue
            miss_rev = [f for f in REQ.findall(expr) if f not in rev]
            miss_cite = [f for f, where in CITE.findall(expr)
                         if f not in (just if where == "justification_fact_ids" else cred)]
            if miss_rev and miss_cite:
                fails["provenance: fact not revealed AND not cited"] += 1
            elif miss_rev:
                fails["provenance: fact not revealed (participants)"] += 1
            elif miss_cite:
                fails["provenance: DM did not cite the fact"] += 1
            else:
                fails["provenance: other"] += 1
    return n_checks, fails


def report(name, group):
    n, f = analyse(group)
    tot_fail = sum(f.values())
    tot = sum(n.values())
    print("\n=== {}  (n={} episodes, {} checks, {} failed = {:.0%})".format(
        name, len(group), tot, tot_fail, tot_fail / tot))
    for k in ("field value", "commitment", "provenance"):
        nf = sum(v for kk, v in f.items() if kk.startswith(k))
        print("  {:12s} {:5d} checks, {:5d} failed ({:.0%} of these checks)".format(
            k, n[k], nf, nf / max(n[k], 1)))
    print("  -- causes, share of all failures --")
    for k, v in f.most_common():
        print("    {:55s} {:5d}  {:.0%}".format(k, v, v / tot_fail))


full = [e for e in eps if required(S[e["uid"]]) <= set(e["revealed"])]
report("ALL {} episodes".format(ARM), eps)
print("  episodes with no readable settlement:", sum(not e["content_results"] for e in eps))
print("  episodes citing a trap (not scored):", sum(e["summary"]["any_trap_cited"] for e in eps))
report("every required fact revealed", full)
near = [e for e in full if sum(not v for v in list(e["content_results"].values())
                                + list(e["provenance_results"].values())) <= 2]
print("\nepisodes failing only 1-2 checks:", len(near), "of", len(full), "fully informed")
dist = collections.Counter(sum(not v for v in list(e["content_results"].values())
                               + list(e["provenance_results"].values())) for e in eps)
print("failed checks per episode (all):", dict(sorted(dist.items())))
