"""Playing a set of meetings for evaluation, and writing the row for the paper table.
Used by step 3 (valid, before and after training) and step 4 (the test set)."""
import collections

import config
import episode
import metrics


def play(run, store, scenarios, llm, strategist, args, tag):
    """Play every scenario once and return the records for `tag`. Meetings already in
    `store` under this tag (from an interrupted run) are kept, not replayed."""
    mcfg = config.meeting_config(args)
    done = store.keys()
    jobs = [{"key": "%s|%s" % (tag, s["uid"]), "scenario": s} for s in scenarios]
    todo = [j for j in jobs if j["key"] not in done]
    run.log("%s: %d meetings (%d already done), strategist: %s"
            % (tag, len(jobs), len(jobs) - len(todo), getattr(strategist, "label", "none")))
    count = [len(jobs) - len(todo)]

    def one(job):
        return episode.run_episode(job["scenario"], llm, mcfg, strategist,
                                   settle_strategy=not args.no_settle_strategy)

    def finished(job, record):
        record["key"], record["phase"] = job["key"], tag
        store.add(record)
        count[0] += 1
        s = record["summary"]
        run.log("[%s %d/%d] %s  pass %.2f  solved %d  revealed %d/%d  strategies: %s"
                % (tag, count[0], len(jobs), record["uid"], s["checks_frac"], s["success"],
                   s["required_revealed"], s["required_reveals"],
                   " | ".join(st["strategy"] or "(none)" for st in record["epo"]["steps"])))

    episode.run_many(todo, one, config.workers(args, llm, strategist, run), finished,
                     seed=(args.seed, "eval", tag.split("|")[0]))
    return [r for r in store.records if r.get("phase") == tag]


def problems(records):
    return dict(collections.Counter(p["what"].split(":")[0].split(" of PF")[0]
                                    for r in records for p in r["problems"]))


def paper_table(summary, name):
    """The row to paste into the table, as text and tab-separated."""
    cols = ("pass_rate", "solved", "content", "prov", "turns")
    groups = [summary["by_group"].get("seen"), summary["by_group"].get("unseen"),
              summary["total"]]
    lines = ["%-30s" % "Method" + "".join(
        "%-52s" % ("%s (n = %d)" % (g.capitalize(), summary["by_group"][g]["n"]))
        for g in ("seen", "unseen") if g in summary["by_group"])
        + "Total (n = %d)" % summary["total"]["n"]]
    cells = ["  ".join("%s %s" % (c, "-" if row[c] is None else "%.3f" % row[c])
                       for c in cols) for row in groups if row]
    lines.append("%-30s" % name + "   |   ".join(cells))
    lines.append("")
    lines.append("tab-separated (pass_rate, solved, content, prov, turns per group):")
    lines.append("\t".join([name] + ["-" if row[c] is None else "%.4f" % row[c]
                                     for row in groups if row for c in cols]))
    return "\n".join(lines) + "\n"


def summarise(records):
    return metrics.summarise(records)
