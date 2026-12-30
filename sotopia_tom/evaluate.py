"""Playing a set of meetings under one or more arms and writing everything a step keeps.
Used by all four steps: they differ in which arms they run, on which split, and in which
settings their command line shows."""
import collections
import os

import arms as arms_mod
import compare
import config
import data
import episode
import info_metrics
import llm as llm_mod
import localmodel
import metrics
import runlog


def scenarios_for(args):
    if args.split == "all":
        rows = data.load_all()
    elif args.split == "test":
        rows = data.load("test_seen") + data.load("test_unseen")
    else:
        rows = data.load(args.split)
    return rows[:args.limit] if args.limit else rows


def models(args):
    """-> (the participants' model, the model for coach / state calls)."""
    weights = not localmodel.one_model(args.llm, args.aux_llm)
    llm = llm_mod.make_llm(args.llm, args.llm_dtype, args.llm_device_map, weights=weights)
    aux = llm if args.aux_llm == args.llm else \
        llm_mod.make_llm(args.aux_llm, args.llm_dtype, args.llm_device_map, weights=weights)
    return llm, aux


def one_line(record):
    """A meeting in one log line."""
    s = record["summary"]
    said = " | ".join((t["text"] or "(nothing)")[:70] for t in record["transcript"]
                      if t["is_chair"] and t["kind"] == "say")
    return "%s  pass %.2f  solved %d  revealed %d/%d  calls %d%s" % (
        record["uid"], s["checks_frac"], s["success"], s["required_revealed"],
        s["required_reveals"], s["llm_calls"], "  chair: " + said if said else "")


def play(run, store, scenarios, llm, aux, args, arm):
    """Play every scenario once under `arm`. Meetings already in `store` (from an
    interrupted run) are kept, not replayed. -> the records of this arm."""
    mcfg = config.meeting_config(args)
    done = store.keys()
    jobs = [{"key": "%s|%s" % (arm, s["uid"]), "seed_key": s["uid"], "scenario": s}
            for s in scenarios]
    todo = [j for j in jobs if j["key"] not in done]
    run.log("%s: %d meetings (%d already done)" % (arm, len(jobs), len(jobs) - len(todo)))
    count = [len(jobs) - len(todo)]

    def one(job):
        return episode.run_episode(job["scenario"], llm, mcfg, arm, args, aux)

    def finished(job, record):
        record["key"] = job["key"]
        store.add(record)
        count[0] += 1
        run.log("[%s %d/%d] %s" % (arm, count[0], len(jobs), one_line(record)))

    episode.run_many(todo, one, config.workers(args, run, llm, aux), finished,
                     seed=args.seed)
    return [r for r in store.records if r["arm"] == arm]


def problems(records):
    return dict(collections.Counter(p["what"].split(":")[0].split(" of PF")[0]
                                    for r in records for p in r["problems"]))


def paper_table(rows):
    """rows: [(name, summary)]. The rows to paste into the table, as text and
    tab-separated."""
    cols = ("pass_rate", "solved", "content", "prov", "turns")
    first = rows[0][1]
    groups = [g for g in ("seen", "unseen") if g in first["by_group"]]
    lines = ["%-40s" % "Method" + "".join(
        "%-52s" % ("%s (n = %d)" % (g.capitalize(), first["by_group"][g]["n"]))
        for g in groups) + "Total (n = %d)" % first["total"]["n"]]
    tabbed = []
    for name, summary in rows:
        blocks = [summary["by_group"][g] for g in groups] + [summary["total"]]
        cells = ["  ".join("%s %s" % (c, "-" if b[c] is None else "%.3f" % b[c])
                           for c in cols) for b in blocks]
        lines.append("%-40s" % name + "   |   ".join(cells))
        tabbed.append("\t".join([name] + ["-" if b[c] is None else "%.4f" % b[c]
                                          for b in blocks for c in cols]))
    lines += ["", "tab-separated (pass_rate, solved, content, prov, turns per group):"]
    return "\n".join(lines + tabbed) + "\n"


def _turn_rows(records):
    """Every chair action next to what the chair had been given, for quoting."""
    rows = []
    for r in records:
        for t in r["transcript"]:
            if not t["is_chair"]:
                continue
            tom = t.get("tom") or {}
            rows.append({
                "uid": r["uid"], "domain": r["domain"], "arm": r["arm"], "turn": t["t"],
                "kind": t["kind"], "text": t["text"],
                "leaked_reasoning": t.get("leaked_reasoning"),
                "note": tom.get("note"), "state": tom.get("state"),
                "meeting_pass_rate": r["summary"]["checks_frac"],
                "needed_facts_on_record": "%d/%d" % (r["summary"]["required_revealed"],
                                                     r["summary"]["required_reveals"])})
    return rows


def _notes(records):
    return [{"uid": r["uid"], "arm": r["arm"], "turn": t["t"], "for": t["name"],
             "is_chair": t["is_chair"], "kind": t["kind"], "note": t["tom"]["note"],
             "words": t["tom"]["note_words"], "sections": t["tom"]["sections"],
             "what_they_then_said": t["text"]}
            for r in records for t in r["transcript"]
            if t.get("tom") and "note" in t["tom"]]


def _states(records):
    out = []
    for r in records:
        if not r["tom"]["initial_states"]:
            continue
        out.append({
            "uid": r["uid"], "arm": r["arm"],
            "initial": {v["name"]: {"state": v["state"], "repairs": v["repairs"],
                                    "raw": v["raw"]}
                        for v in r["tom"]["initial_states"].values()},
            "by_turn": [{"turn": t["t"], "for": t["name"], "is_chair": t["is_chair"],
                         "new_messages": t["tom"].get("new_messages"),
                         "repairs": t["tom"].get("repairs", []),
                         "state": t["tom"]["state"], "what_they_then_said": t["text"]}
                        for t in r["transcript"] if t.get("tom") and "state" in t["tom"]]})
    return out


def run_arms(step, args, arm_list, doc):
    """The whole of a step: play, summarise, write. -> the results dict."""
    cfg = config.as_dict(args)
    cfg["arms"] = list(arm_list)
    run = runlog.Run(config.HERE, step, args.run_name, cfg)
    scenarios = scenarios_for(args)
    llm, aux = models(args)
    run.log("%s: arms %s, split %s (%d scenarios), who: %s, privacy: %s, trigger line: %s"
            % (step, ", ".join(arm_list), args.split, len(scenarios), args.who,
               args.privacy, "no" if args.no_trigger_line else "yes"))
    store = runlog.Conversations(run)
    if not store.records and os.path.exists(run.path("conversations.json")):
        store.records = run.load_json("conversations.json")   # played by an earlier start
    by_arm = {arm: play(run, store, scenarios, llm, aux, args, arm) for arm in arm_list}

    per_arm, warnings = {}, []
    for arm, records in by_arm.items():
        stats = episode.arm_stats(records)
        per_arm[arm] = {
            "name": arms_mod.NAMES[arm],
            "n_meetings": len(records),
            "metrics": metrics.summarise(records),
            "info_metrics": info_metrics.summarise(records),
            "needed_facts_on_record_by_turn": info_metrics.coverage_by_turn(records),
            "behaviour": stats,
            "model_output_problems": problems(records),
            "llm_calls": sum(r["summary"]["llm_calls"] for r in records),
            "extra_calls": sum(r["summary"]["aux_calls"] for r in records),
        }
        total = per_arm[arm]["metrics"]["total"]
        if total["settled"] is not None and total["settled"] < 0.9:
            warnings.append("%s: only %.0f%% of the meetings ended with a readable "
                            "settlement" % (arm, 100 * total["settled"]))
        for who, key in (("the chair", "chair_turns_with_leaked_reasoning"),
                         ("the other participants", "other_turns_with_leaked_reasoning")):
            if (stats.get(key) or 0) > 0.1:
                warnings.append("%s: in %.0f%% of their turns %s said their reasoning "
                                "aloud (steps or lists in the spoken text)"
                                % (arm, 100 * stats[key], who))
        if (stats.get("state", {}).get("update_not_json") or 0) > 0.1:
            warnings.append("%s: %.0f%% of the state updates were not readable JSON (the "
                            "previous state was used); raise --belief_max_tokens"
                            % (arm, 100 * stats["state"]["update_not_json"]))
        if (stats.get("state", {}).get("initial_not_json") or 0) > 0.1:
            warnings.append("%s: %.0f%% of the initial states were not readable JSON (an "
                            "empty state was used)"
                            % (arm, 100 * stats["state"]["initial_not_json"]))
        if (stats.get("coach", {}).get("over_150_words") or 0) > 0.5:
            warnings.append("%s: %.0f%% of the coach's notes are longer than the paper's "
                            "150 words" % (arm, 100 * stats["coach"]["over_150_words"]))
        if (stats.get("coach", {}).get("all_sections_present") or 1) < 0.7:
            warnings.append("%s: only %.0f%% of the coach's notes have all their sections"
                            % (arm, 100 * stats["coach"]["all_sections_present"]))
    if args.who == "all" and any(a != "none" for a in arm_list):
        warnings.append("--who all: the other participants are prompted with the strategy "
                        "too, so these rows are NOT comparable with baselines that change "
                        "only the chair (PPDPP, EPO). Use --who chair for that.")
    if args.split == "all":
        warnings.append("--split all includes train and valid scenarios")

    baseline = "none" if "none" in by_arm else arm_list[0]
    comparison = compare.table(by_arm, baseline) if len(by_arm) > 1 else None
    results = {
        "step": step, "split": args.split, "llm": args.llm, "aux_llm": args.aux_llm,
        "who": args.who, "privacy": args.privacy,
        "trigger_line": not args.no_trigger_line,
        "settle_scaffold": not args.no_settle_scaffold,
        "n_scenarios": len(scenarios), "arms": per_arm,
        "paired_comparison": {"baseline": baseline, "arms": comparison}
        if comparison else None,
        "warnings": warnings,
    }

    # ---------------------------------------------------------------- files
    records = store.finalise()
    rows = [(arms_mod.NAMES[a], per_arm[a]["metrics"]) for a in arm_list]
    with open(run.path("paper_table.txt"), "w", encoding="utf-8") as f:
        f.write(paper_table(rows))
        if comparison:
            f.write("\n" + compare.format_table(comparison, baseline) + "\n")
    run.save_json("info_metrics.json", {a: per_arm[a]["info_metrics"] for a in arm_list})
    run.save_json("chair_turns.json", _turn_rows(records))
    notes, states = _notes(records), _states(records)
    if notes:
        run.save_json("coach_notes.json", notes)
    if states:
        run.save_json("belief_states.json", states)

    # ---------------------------------------------------------------- plots
    labels = list(arm_list)
    cols = ("pass_rate", "solved", "content", "prov")
    runlog.plot_bars(run.path("arms.png"), "Scores by arm (%s)" % args.split, "score",
                     labels, {c: [per_arm[a]["metrics"]["total"][c] for a in labels]
                              for c in cols})
    runlog.plot_bars(run.path("info_metrics.png"),
                     "Information metrics by arm (%s)" % args.split, "score", labels,
                     {c: [per_arm[a]["info_metrics"]["total"][c] for a in labels]
                      for c in ("ia", "eff", "infomgmt", "precision")})
    turns = list(range(1, 13))
    runlog.plot_lines(run.path("coverage_by_turn.png"),
                      "Needed facts on the record, turn by turn (%s)" % args.split, "turn",
                      "share of the needed facts",
                      {a: (turns, per_arm[a]["needed_facts_on_record_by_turn"])
                       for a in labels})
    runlog.plot_bars(run.path("calls.png"), "Model calls per meeting", "calls", labels, {
        "utterances": [(per_arm[a]["behaviour"]["llm_calls_per_meeting"] or 0)
                       - (per_arm[a]["behaviour"]["extra_calls_per_meeting"] or 0)
                       for a in labels],
        "coach / state calls": [per_arm[a]["behaviour"]["extra_calls_per_meeting"]
                                for a in labels]})
    for a in labels:
        tag = "" if len(labels) == 1 else "_" + a
        summary = per_arm[a]["metrics"]
        for plot, block in (("by_domain", summary["by_domain"]),
                            ("by_participants", summary["by_participants"])):
            keys = list(block)
            runlog.plot_bars(run.path("%s%s.png" % (plot, tag)),
                             "%s on %s, %s" % (arms_mod.NAMES[a], args.split,
                                               plot.replace("_", " ")), "score", keys,
                             {c: [block[k][c] or 0.0 for k in keys] for c in cols})
        coach = per_arm[a]["behaviour"].get("coach")
        if coach:
            words = [n["words"] for n in notes if n["arm"] == a]
            edges = [0, 50, 100, 150, 200, 10 ** 9]
            names = ["0-49", "50-99", "100-150", "151-200", "over 200"]
            hist = [sum(lo <= w < hi or (hi == 150 and w == 150) for w in words)
                    for lo, hi in zip(edges, edges[1:])]
            runlog.plot_bars(run.path("note_length%s.png" % tag),
                             "Length of the coach's notes (paper: 100-150 words)",
                             "notes", names, {"notes": hist})
            keys = list(coach["section_present"])
            runlog.plot_bars(run.path("sections_present%s.png" % tag),
                             "Share of the coach's notes that have each section", "share",
                             keys, {"share": [coach["section_present"][k] for k in keys]})
        state = per_arm[a]["behaviour"].get("state")
        if state:
            xs, items, needed = episode.state_series(by_arm[a])
            runlog.plot_lines(run.path("state_size%s.png" % tag),
                              "The chair's state at each of its actions", "chair action",
                              "items", {"items in the state": (xs, items),
                                        "items it still lists as needed": (xs, needed)})
            runlog.plot_bars(run.path("state_repairs%s.png" % tag),
                             "State calls whose reply had to be repaired", "share",
                             ["initial: repaired", "initial: not JSON", "update: repaired",
                              "update: not JSON"],
                             {"share": [state["initial_repaired"], state["initial_not_json"],
                                        state["update_repaired"], state["update_not_json"]]})
    run.save_json("results.json", results)

    # ---------------------------------------------------------------- log
    for a in arm_list:
        run.log("")
        run.log(metrics.format_table(per_arm[a]["metrics"],
                                     "%s (%s)" % (a, args.split)))
        run.log(info_metrics.format_table(per_arm[a]["info_metrics"], "  information"))
        run.log("behaviour: %s" % per_arm[a]["behaviour"])
    if comparison:
        run.log("\n" + compare.format_table(comparison, baseline))
    for w in warnings:
        run.log("WARNING: " + w)
    run.log("\n%s done -> %s" % (step, run.dir))
    return results
