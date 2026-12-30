"""Playing a set of meetings and writing what a step keeps. Used by every step.

A ROW is one way of playing the meetings, always with the shared prompts:

    unsteered    the frozen model, as it is
    selfclone    the prefix of stage 1 (it was fitted to change nothing)
    dat          the prefix after the offline RL (one row per checkpoint in step 3)

Only the steered participants (the chair, decision D1) ever get a prefix. They are decoded
like everyone else in every row (decision D10, --chair_temperature -1), so the rows differ
only in the prefix.
"""
import collections

import compare
import config
import data
import episode
import info_metrics
import localmodel
import metrics
import runlog
import steering


def scenarios_for(split, limit=0):
    if split == "all":
        rows = data.load_all()
    elif split == "test":
        rows = data.load("test_seen") + data.load("test_unseen")
    else:
        rows = data.load(split)
    return rows[:limit] if limit else rows


def run_many(jobs, play, workers, on_done, seed=None):
    """Run play(job) for every job and hand each result to on_done(job, result), in the
    main thread and in the order of `jobs`. workers > 1 plays jobs in parallel threads; a
    model in this process batches what they ask for (localmodel.py).

    seed: each job is seeded from (seed, job["seed_key"]), so it replays the same
    whatever ran before it or beside it."""
    localmodel.run_jobs(jobs, play, workers, on_done, None if seed is None else (
        lambda job: runlog.set_seed(runlog.episode_seed(seed, "meeting", job["seed_key"]))))


def one_line(record):
    s = record["summary"]
    said = " | ".join((t["text"] or "(nothing)")[:60] for t in record["transcript"]
                      if t["is_chair"] and t["kind"] == "say")
    return "%s  pass %.2f  solved %d  needed facts %d/%d  calls %d%s" % (
        record["uid"], s["checks_frac"], s["success"], s["required_revealed"],
        s["required_reveals"], s["llm_calls"], "  chair: " + said if said else "")


def play_row(run, store, scenarios, row, args, steerer, planner=None, which="rl"):
    """Play every scenario once as `row`. Meetings already in `store` are kept.
    steerer: the frozen model (it speaks for everyone). planner None: no prefix for anyone;
    otherwise which="clone" | "rl" picks the action. -> the records of this row."""
    done = store.keys()
    jobs = [{"key": "%s|%s" % (row, s["uid"]), "seed_key": s["uid"], "scenario": s}
            for s in scenarios]
    todo = [j for j in jobs if j["key"] not in done]
    run.log("%s: %d meetings (%d already done)" % (row, len(jobs), len(jobs) - len(todo)))
    count = [len(jobs) - len(todo)]

    def one(job):
        record, _ = episode.play(job["scenario"], steerer, config.meeting_config(args),
                                 planner=planner, which=which,
                                 temperature=None if args.chair_temperature < 0
                                 else args.chair_temperature)
        record["arm"] = row
        return record

    def finished(job, record):
        record["key"] = job["key"]
        store.add(record)
        count[0] += 1
        run.log("[%s %d/%d] %s" % (row, count[0], len(jobs), one_line(record)))

    run_many(todo, one, localmodel.workers(args.workers, steerer), finished, seed=args.seed)
    return [r for r in store.records if r["arm"] == row]


class Probes:
    """A few valid meetings played before and after a training stage, so that every training
    step leaves conversations behind. A sanity check, not a result."""

    def __init__(self, run, store, args, steerer):
        self.run, self.store, self.args, self.steerer = run, store, args, steerer
        self.scenarios = scenarios_for("valid", args.probe_meetings) \
            if args.probe_meetings else []
        self.rows = {}

    def play(self, row, planner=None, which="rl"):
        if not self.scenarios:
            return
        recs = play_row(self.run, self.store, self.scenarios, "probe_" + row, self.args,
                        self.steerer, planner, which)
        self.rows[row] = summarise(recs)
        t = self.rows[row]["metrics"]["total"]
        self.run.log("probe %s: pass rate %.3f, solved %.3f, settled %.3f (%d valid meetings)"
                     % (row, t["pass_rate"], t["solved"], t["settled"], len(recs)))
        names = list(self.rows)
        runlog.plot_bars(self.run.path("probes.png"),
                         "Probe: %d valid meetings" % len(recs), "score", names,
                         {c: [self.rows[r]["metrics"]["total"][c] for r in names]
                          for c in ("pass_rate", "solved", "settled")})

    def summary(self):
        return {"meetings": len(self.scenarios), "rows": self.rows}


def problems(records):
    return dict(collections.Counter(p["what"].split(":")[0].split(" of PF")[0]
                                    for r in records for p in r["problems"]))


def behaviour(records):
    """How the participants wrote, apart from how the meeting scored."""
    n = len(records)
    if not n:
        return {"meetings": 0}
    turns = [t for r in records for t in r["transcript"]]
    chair = [t for t in turns if t["is_chair"] and t["kind"] == "say"]
    other = [t for t in turns if not t["is_chair"]]

    def share(xs, total):
        return round(sum(xs) / total, 4) if total else None

    def mean(xs):
        xs = list(xs)
        return round(sum(xs) / len(xs), 3) if xs else None

    kinds = collections.Counter(p["what"].split(":")[0].split(";")[0]
                                for r in records for p in r["problems"])
    return {
        "meetings": n,
        "settlement_readable": share((r["summary"]["settled"] for r in records), n),
        "chair_said_nothing": share((not t["text"] for t in chair), len(chair)),
        "others_reply_not_json": share(
            [kinds.get("advisor reply was not JSON", 0)], len(other)),
        "others_reply_cut_off": share(
            [kinds.get("advisor JSON was incomplete", 0)], len(other)),
        "mean_words_chair": mean(len(t["text"].split()) for t in chair),
        "mean_words_others": mean(len(t["text"].split()) for t in other),
        "reveals_per_other_turn": mean(len(t["reveal"]) for t in other),
        "problems_per_meeting": mean(r["summary"]["problems"] for r in records),
        "llm_calls_per_meeting": mean(r["summary"]["llm_calls"] for r in records),
    }


def summarise(records):
    return {"n_meetings": len(records),
            "metrics": metrics.summarise(records),
            "info_metrics": info_metrics.summarise(records),
            "needed_facts_on_record_by_turn": info_metrics.coverage_by_turn(records),
            "behaviour": behaviour(records),
            "steering": steering.summary(records),
            "model_output_problems": problems(records),
            "llm_calls": sum(r["summary"]["llm_calls"] for r in records)}


def paper_table(rows):
    """rows: [(name, metrics summary)]. The rows to paste into the table, as text and
    tab-separated."""
    cols = ("pass_rate", "solved", "content", "prov", "turns")
    first = rows[0][1]
    groups = [g for g in ("seen", "unseen") if g in first["by_group"]]
    lines = ["%-44s" % "Method" + "".join(
        "%-52s" % ("%s (n = %d)" % (g.capitalize(), first["by_group"][g]["n"]))
        for g in groups) + "Total (n = %d)" % first["total"]["n"]]
    tabbed = []
    for name, summary in rows:
        blocks = [summary["by_group"][g] for g in groups] + [summary["total"]]
        cells = ["  ".join("%s %s" % (c, "-" if b[c] is None else "%.3f" % b[c])
                           for c in cols) for b in blocks]
        lines.append("%-44s" % name + "   |   ".join(cells))
        tabbed.append("\t".join([name] + ["-" if b[c] is None else "%.4f" % b[c]
                                          for b in blocks for c in cols]))
    lines += ["", "tab-separated (pass_rate, solved, content, prov, turns per group):"]
    return "\n".join(lines + tabbed) + "\n"


def turn_rows(records):
    """Every spoken turn next to its meeting's score, for quoting."""
    return [{"uid": r["uid"], "domain": r["domain"], "arm": r["arm"], "turn": t["t"],
             "speaker": t["name"], "is_chair": t["is_chair"], "kind": t["kind"],
             "text": t["text"], "reveal": t["reveal"],
             "meeting_pass_rate": r["summary"]["checks_frac"],
             "needed_facts_on_record": "%d/%d" % (r["summary"]["required_revealed"],
                                                  r["summary"]["required_reveals"])}
            for r in records for t in r["transcript"] if t["kind"] == "say"]


def write(run, by_row, names, split, baseline=None):
    """Files and plots of an evaluation step. by_row: {row: records}. -> (per-row
    summaries, paired comparison or None)."""
    per_row = {row: summarise(records) for row, records in by_row.items()}
    rows = list(by_row)
    comparison = None
    if len(rows) > 1:
        baseline = baseline or rows[0]
        comparison = compare.table(by_row, baseline)
    with open(run.path("paper_table.txt"), "w", encoding="utf-8") as f:
        f.write(paper_table([(names[r], per_row[r]["metrics"]) for r in rows]))
        if comparison:
            f.write("\n" + compare.format_table(comparison, baseline) + "\n")
    run.save_json("info_metrics.json", {r: per_row[r]["info_metrics"] for r in rows})
    run.save_json("turns.json", [x for r in rows for x in turn_rows(by_row[r])])

    cols = ("pass_rate", "solved", "content", "prov")
    runlog.plot_bars(run.path("rows.png"), "Scores (%s)" % split, "score", rows,
                     {c: [per_row[r]["metrics"]["total"][c] for r in rows] for c in cols})
    runlog.plot_bars(run.path("info_metrics.png"), "Information metrics (%s)" % split,
                     "score", rows,
                     {c: [per_row[r]["info_metrics"]["total"][c] for r in rows]
                      for c in ("ia", "eff", "infomgmt", "precision")})
    turns = list(range(1, 13))
    runlog.plot_lines(run.path("coverage_by_turn.png"),
                      "Needed facts on the record, turn by turn (%s)" % split, "turn",
                      "share of the needed facts",
                      {r: (turns, per_row[r]["needed_facts_on_record_by_turn"])
                       for r in rows})
    for r in rows:
        tag = "" if len(rows) == 1 else "_" + r
        summary = per_row[r]["metrics"]
        for plot, block in (("by_domain", summary["by_domain"]),
                            ("by_participants", summary["by_participants"])):
            keys = list(block)
            runlog.plot_bars(run.path("%s%s.png" % (plot, tag)),
                             "%s on %s, %s" % (names[r], split, plot.replace("_", " ")),
                             "score", keys,
                             {c: [block[k][c] or 0.0 for k in keys] for c in cols})
    for r in rows:
        run.log("")
        run.log(metrics.format_table(per_row[r]["metrics"], "%s (%s)" % (r, split)))
        run.log(info_metrics.format_table(per_row[r]["info_metrics"], "  information"))
        run.log("behaviour: %s" % per_row[r]["behaviour"])
        if per_row[r]["steering"]:
            run.log("steering: %s" % per_row[r]["steering"])
    if comparison:
        run.log("\n" + compare.format_table(comparison, baseline))
    return per_row, comparison


def warnings_for(per_row):
    out = []
    for row, summary in per_row.items():
        b, total = summary["behaviour"], summary["metrics"]["total"]
        if total["settled"] is not None and total["settled"] < 0.9:
            out.append("%s: only %.0f%% of the meetings ended with a readable settlement"
                       % (row, 100 * total["settled"]))
        if (b.get("others_reply_not_json") or 0) > 0.1:
            out.append("%s: %.0f%% of the other participants' replies were not JSON (used "
                       "as plain speech, no reveal)" % (row, 100 * b["others_reply_not_json"]))
        if (b.get("chair_said_nothing") or 0) > 0.05:
            out.append("%s: the chair said nothing in %.0f%% of its spoken turns"
                       % (row, 100 * b["chair_said_nothing"]))
        st = summary.get("steering")
        if st and (st["cosine_between_meetings"] or 0) > 0.95:
            out.append("%s: the actions of different meetings point the same way (cosine "
                       "%.2f): a constant prefix, not a policy"
                       % (row, st["cosine_between_meetings"]))
    return out
