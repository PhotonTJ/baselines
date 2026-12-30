"""The numbers reported for a set of finished meetings. Same definitions as the paper table.

    Pass Rate  mean over meetings of (checks passed / checks total)
    Solved     share of meetings where every check passed
    Content    content checks passed / content checks total, pooled over meetings
    Prov.      provenance checks passed / provenance checks total, pooled over meetings
    Turns      mean number of utterances up to the settlement, over meetings that settled

Extra columns, for analysis rather than the table: how often a settlement was produced,
how many facts were revealed, what share of the facts that had to be revealed were, and
how many distractors were put on the record.
"""
import collections

COLUMNS = ("n", "pass_rate", "solved", "content", "prov", "turns", "settled",
           "reveals", "required_revealed", "distractors_revealed", "problems")


def _mean(xs):
    xs = list(xs)
    return round(sum(xs) / len(xs), 4) if xs else None


def row(summaries):
    """One table row from a list of per-meeting `summary` dicts."""
    s = list(summaries)
    if not s:
        return {c: None for c in COLUMNS} | {"n": 0}
    settled = [x for x in s if x["settled"]]
    content_total = sum(x["content_total"] for x in s)
    prov_total = sum(x["prov_total"] for x in s)
    needed = sum(x["required_reveals"] for x in s)
    return {
        "n": len(s),
        "pass_rate": _mean(x["checks_frac"] for x in s),
        "solved": _mean(x["success"] for x in s),
        "content": round(sum(x["content_passed"] for x in s) / content_total, 4)
        if content_total else None,
        "prov": round(sum(x["prov_passed"] for x in s) / prov_total, 4)
        if prov_total else None,
        "turns": _mean(x["turns_to_settle"] for x in settled),
        "settled": _mean(x["settled"] for x in s),
        "reveals": _mean(x["reveals"] for x in s),
        "required_revealed": round(sum(x["required_revealed"] for x in s) / needed, 4)
        if needed else None,
        "distractors_revealed": _mean(x["distractors_revealed"] for x in s),
        "problems": _mean(x["problems"] for x in s),
    }


def summarise(records):
    """total / seen / unseen / per domain / per meeting size, from meeting records."""
    groups = collections.defaultdict(list)
    for r in records:
        s = r["summary"]
        groups[("total", "total")].append(s)
        if r.get("eval_group"):
            groups[("group", r["eval_group"])].append(s)
        groups[("domain", r["domain"])].append(s)
        groups[("participants", str(r["num_agents"]))].append(s)
    out = {"total": row(groups[("total", "total")]),
           "by_group": {}, "by_domain": {}, "by_participants": {}}
    for (kind, key), items in sorted(groups.items()):
        if kind != "total":
            out["by_" + kind][key] = row(items)
    return out


def format_table(summary, title=""):
    """The summary as plain text, for the log."""
    cols = ("n", "pass_rate", "solved", "content", "prov", "turns", "settled")
    head = "%-34s" % (title or "") + "".join("%10s" % c for c in cols)
    lines = [head, "-" * len(head)]

    def add(label, r):
        cells = "".join("%10s" % ("-" if r[c] is None else
                                  r[c] if c == "n" else "%.3f" % r[c]) for c in cols)
        lines.append("%-34s%s" % (label, cells))

    for key in ("seen", "unseen"):
        if key in summary["by_group"]:
            add(key, summary["by_group"][key])
    add("total", summary["total"])
    for key, r in summary["by_participants"].items():
        add("  %s participants" % key, r)
    for key, r in summary["by_domain"].items():
        add("  %s" % key, r)
    return "\n".join(lines)
