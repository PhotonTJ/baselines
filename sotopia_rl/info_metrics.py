"""The paper's information-management metrics, read off the meeting record. No LLM judge.

The paper scores four things with a GPT judge and reports their geometric mean:

    DA   disclosure alignment: did the agent share what it may, and nothing it must not
    IA   inquiry alignment: did the agent ask for and obtain what it needs
    CPV  critical policy violations: 'MUST NOT share' items that leaked
    EFF  efficiency: how early the needed items were acquired

In a CSA meeting a fact is disclosed by an explicit `reveal`, and the scenario says which
facts the decision needs on the record. So two of the four can be read off exactly:

    IA   share of the facts the decision needs that reached the record
    EFF  max(0, 1 - (median(t_k) - 1) / (T - 1)), the paper's formula with
         t_k = the turn fact k went on the record (T + 1 if it never did),
         T   = the meeting's turn cap
    InfoMgmt = (IA * EFF) ** 1/2, per meeting, then averaged (the paper averages per
         scenario too; its mean is over four terms)

DA and CPV are NOT reported: CSA has no forbidden items, and whether a fact's "bring this
up when" condition was met when it was revealed cannot be decided without a judge. What is
reported instead, as plain counts: `precision` (needed facts among everything revealed)
and the number of distractors on the record.

Two more, for the paper's observation that exchange is front-loaded:
    first_round   share of the needed facts on the record after everyone has spoken once
    later         share that arrived after the chair's second turn
"""
import collections
import statistics

COLUMNS = ("ia", "eff", "infomgmt", "precision", "first_round", "later",
           "distractors_revealed")


def one(record):
    """The metrics of one finished meeting."""
    needed = list(record["required_facts"])
    revealed = record["revealed"]
    cap = record["summary"]["turn_cap"]
    n_agents = record["num_agents"]
    on_record = [f for f in needed if f in revealed]
    ia = len(on_record) / len(needed) if needed else None
    if needed:
        t = [revealed.get(f, cap + 1) for f in needed]
        eff = max(0.0, 1.0 - (statistics.median(t) - 1) / (cap - 1))
    else:
        eff = None
    return {
        "ia": ia,
        "eff": eff,
        "infomgmt": (ia * eff) ** 0.5 if needed else None,
        "precision": len(on_record) / len(revealed) if revealed else None,
        "first_round": sum(revealed[f] <= n_agents for f in on_record) / len(needed)
        if needed else None,
        "later": sum(revealed[f] > n_agents for f in on_record) / len(needed)
        if needed else None,
        "distractors_revealed": record["summary"]["distractors_revealed"],
    }


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def row(infos):
    infos = list(infos)
    return dict({"n": len(infos)}, **{c: _mean(i[c] for i in infos) for c in COLUMNS})


def summarise(records):
    groups = collections.defaultdict(list)
    for r in records:
        groups["total"].append(r["info"])
        if r.get("eval_group"):
            groups[r["eval_group"]].append(r["info"])
    return {k: row(v) for k, v in sorted(groups.items())}


def coverage_by_turn(records, last=12):
    """Mean share of the needed facts on the record after turn 1 .. `last`."""
    out = []
    for t in range(1, last + 1):
        shares = [sum(r["revealed"].get(f, 10 ** 6) <= t for f in r["required_facts"])
                  / len(r["required_facts"]) for r in records if r["required_facts"]]
        out.append(round(sum(shares) / len(shares), 4) if shares else None)
    return out


def format_table(summary, title=""):
    cols = ("n",) + COLUMNS
    head = "%-34s" % title + "".join("%13s" % c[:12] for c in cols)
    lines = [head, "-" * len(head)]
    for key in ("seen", "unseen", "total"):
        if key in summary:
            r = summary[key]
            lines.append("%-34s" % key + "".join(
                "%13s" % ("-" if r[c] is None else r[c] if c == "n" else "%.3f" % r[c])
                for c in cols))
    return "\n".join(lines)
