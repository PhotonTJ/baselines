"""Playing a set of meetings and writing what a step keeps. Used by steps 1, 3 and 4.

A ROW is one way of playing the meetings:

    untrained   the base model with the shared prompts
    student     the trained adapters with the shared prompts - no rating, no strategy, no
                hidden call: exactly the prompts the untrained row gets
    teacher     the expert model with strategy injection left on at test time. A reference
                for what the corpus was made of, NOT a method: with --signal exact the
                strategy is picked from the answer key.

WHO THE STUDENT PLAYS, and how it is decoded (`voices`): with --who all every participant,
with --who chair the chair only (the others are the base model, sampled like every other
baseline's). The student is greedy by default (--student_temperature 0); the untrained row
is decoded the same way, so the two rows differ only in the weights.
"""
import collections

import compare
import config
import data
import generate
import info_metrics
import localmodel
import metrics
import runlog
import sdiv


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


def voices(scenario, args, who, model):
    """Which participants `model` speaks for, and at what temperature."""
    t = None if args.student_temperature < 0 else args.student_temperature
    ids = [a["agent_id"] for a in scenario["agents"]] if who == "all" \
        else [scenario["decision_maker"]]
    return {i: {"llm": model, "temperature": t} for i in ids}


def one_line(record):
    s = record["summary"]
    said = " | ".join((t["text"] or "(nothing)")[:60] for t in record["transcript"]
                      if t["is_chair"] and t["kind"] == "say")
    return "%s  pass %.2f  solved %d  needed facts %d/%d  calls %d%s" % (
        record["uid"], s["checks_frac"], s["success"], s["required_revealed"],
        s["required_reveals"], s["llm_calls"], "  chair: " + said if said else "")


def play_row(run, store, scenarios, row, args, base, who, model=None, expert=None,
             embed=None):
    """Play every scenario once as `row`. Meetings already in `store` are kept.
    base: the model of every participant the student does not play.
    model: what plays the student's part (the student, or the base model for the
    untrained row). expert: the teacher row's model. -> the records of this row."""
    done = store.keys()
    jobs = [{"key": "%s|%s" % (row, s["uid"]), "seed_key": s["uid"], "scenario": s}
            for s in scenarios]
    todo = [j for j in jobs if j["key"] not in done]
    run.log("%s: %d meetings (%d already done)" % (row, len(jobs), len(jobs) - len(todo)))
    count = [len(jobs) - len(todo)]

    def one(job):
        s = job["scenario"]
        if row.startswith("teacher"):
            r = generate.play(s, expert, config.meeting_config(args, expert=True), args,
                              args.corpus)
        else:
            r = generate.play(s, base, config.meeting_config(args), args, "raw",
                              voices=voices(s, args, who, model))
        r["arm"] = row
        r["sdiv"] = sdiv.one(r, embed, args.sdiv_alpha) if embed else None
        return r

    def finished(job, record):
        record["key"] = job["key"]
        store.add(record)
        count[0] += 1
        run.log("[%s %d/%d] %s" % (row, count[0], len(jobs), one_line(record)))

    run_many(todo, one, config.workers(args, run, base, model, expert), finished,
             seed=args.seed)
    return [r for r in store.records if r["arm"] == row]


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
        "extra_calls_per_meeting": mean(r["summary"]["aux_calls"] for r in records),
    }


def summarise(records):
    return {"n_meetings": len(records),
            "metrics": metrics.summarise(records),
            "info_metrics": info_metrics.summarise(records),
            "needed_facts_on_record_by_turn": info_metrics.coverage_by_turn(records),
            "s_div": sdiv.summarise(records),
            "behaviour": behaviour(records),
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
             "strategy": (t.get("omega") or {}).get("strategy"),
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
        run.log("S_div: %s" % per_row[r]["s_div"])
        run.log("behaviour: %s" % per_row[r]["behaviour"])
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
    return out
