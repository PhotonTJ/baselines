"""STEP 1 of 4 - play the episodes and label every action.

    python step1_collect.py --run_name episodes --episode_llm "" --episodes_per_scenario 1 --judge_llm "" --judge_temperature 0 --attribution computed --temperature 0.8 --top_p 0.95 --top_k 20 --advisor_max_tokens 160 --chair_max_tokens 96 --settle_max_tokens 768 --seed 1

For every train scenario (720):
  1. one plain meeting played by --episode_llm (default --llm, Qwen3-8B playing itself,
     decision R3), sampled like every baseline's meetings;
  2. the episode scores G (decision R5): goal = the verifier's pass rate, knowledge = the
     share of the needed facts that reached the record, relationship = the judge's -5..5
     for each participant (one call per meeting);
  3. the attribution A of every spoken action (decision R6, computed; --attribution llm is
     the paper's), and the reward r = G * A per dimension.

Calls: one per turn (~6,010 for 720 meetings) + one judge call per meeting (720), + with
--attribution llm one per participant and dimension (~12,150).

Writes runs/step1_collect/<run_name>/:
    conversations.json   every episode turn by turn; each labelled turn carries "rl":
                         {"A", "r", "facts", "checks"}; each episode "rl": {"G", the judge's
                         reply, who it could not score, the attribution calls}
    labels.jsonl         one row per action (labels.py): its plain prompt, the action, the
                         record before it, r per dimension - what step 2 trains on
    results.json         the episodes' scores; G and r per dimension; how much of the
                         reward the attribution put on chair turns, on participants' turns,
                         on turns that revealed; judge failures; label counts
    rewards_by_dimension.png  episode_scores_goal.png  episode_scores_knowledge.png
    coverage_by_turn.png
    config.json  log.txt
The run can be restarted with the same --run_name and picks up where it stopped.
"""
import collections
import os
import statistics

import attribution
import config
import evaluate
import info_metrics
import labels
import llm as llm_mod
import localmodel
import metrics
import runlog
import episode


def main():
    ap = config.parser(__doc__.split("\n\n")[0], ["model", "meeting", "episodes"])
    g = ap.add_argument_group("step 1")
    g.add_argument("--split", default="train", choices=["train", "valid"],
                   help="train (the paper's episodes come from its training scenarios)")
    args = config.parse(ap)
    run = runlog.Run(config.HERE, config.STEP1, args.run_name or "episodes",
                     config.as_dict(args))
    runlog.set_seed(args.seed)

    spec = args.episode_llm or args.llm
    weights = not localmodel.one_model(spec, args.judge_llm, args.attributor_llm
                                       if args.attribution == "llm" else "")
    player = llm_mod.make_llm(spec, args.llm_dtype, args.llm_device_map, role="EPISODES",
                              weights=weights)
    models = {spec: player}

    def model(name):
        name = name or spec
        if name not in models:
            models[name] = llm_mod.make_llm(name, args.llm_dtype, args.llm_device_map,
                                            role="JUDGE", weights=weights)
        return models[name]

    judge = model(args.judge_llm)
    attributor = model(args.attributor_llm) if args.attribution == "llm" else None
    scenarios = evaluate.scenarios_for(args.split, args.limit)
    by_uid = {s["uid"]: s for s in scenarios}
    store = runlog.Conversations(run)
    if not store.records and os.path.exists(run.path("conversations.json")):
        store.records = run.load_json("conversations.json")    # finished, then reopened
    done = store.keys()
    jobs = [{"key": "%s|%d" % (s["uid"], k), "seed_key": "%s|%d" % (s["uid"], k),
             "scenario": s, "k": k}
            for s in scenarios for k in range(args.episodes_per_scenario)]
    todo = [j for j in jobs if j["key"] not in done]
    run.log("%d episodes by %s (%d already done); judge %s; attribution %s"
            % (len(jobs), spec, len(jobs) - len(todo), args.judge_llm or spec,
               args.attribution))
    count = [len(jobs) - len(todo)]

    def one(job):
        s = job["scenario"]
        r = episode.play(s, player, config.meeting_config(args))
        rel, reply, missing = attribution.judge_relationship(
            s, r, judge, args.judge_max_tokens, args.judge_temperature)
        G = attribution.episode_scores(s, r, rel)
        calls = []
        if args.attribution == "computed":
            A = attribution.computed(s, r, args.label_settlement)
        else:
            A, calls = attribution.by_llm(s, r, attributor, attribution.DIMS,
                                          args.attribution_max_tokens, 0.0,
                                          args.label_settlement)
            for t, a in attribution.computed(s, r, args.label_settlement).items():
                A[t]["facts"], A[t]["checks"] = a["facts"], a["checks"]
        R = attribution.rewards(s, r, G, A)
        for turn in r["transcript"]:
            if turn["t"] in A:
                turn["rl"] = {"A": {d: A[turn["t"]][d] for d in attribution.DIMS},
                              "r": R[turn["t"]], "facts": A[turn["t"]]["facts"],
                              "checks": A[turn["t"]]["checks"]}
        r["arm"] = "episode"
        r["episode"] = job["k"]
        r["rl"] = {"G": G, "judge_reply": reply, "judge_missing": missing,
                   "attribution": args.attribution, "attribution_calls": calls}
        return r

    def finished(job, record):
        record["key"] = job["key"]
        store.add(record)
        count[0] += 1
        G = record["rl"]["G"]
        run.log("[%d/%d] %s  G goal %.2f knowledge %.2f relationship %s"
                % (count[0], len(jobs), evaluate.one_line(record), G["goal"],
                   G["knowledge"], " ".join("%g" % v for v in G["relationship"].values())))

    evaluate.run_many(todo, one, config.workers(args, run, player, judge, attributor),
                      finished, seed=args.seed)
    records = store.finalise()

    # ---- labels
    rows = []
    for r in records:
        s = by_uid[r["uid"]]
        A = {t["t"]: dict(t["rl"]["A"], facts=t["rl"]["facts"], checks=t["rl"]["checks"])
             for t in r["transcript"] if "rl" in t}
        R = {t["t"]: t["rl"]["r"] for t in r["transcript"] if "rl" in t}
        for e in labels.rows(s, r, R, r["rl"]["G"], A):
            e["episode"] = r["episode"]
            e["uid_episode"] = r["key"]
            rows.append(e)
    labels.save(run.path("labels.jsonl"), rows)
    results = summary(run, args, records, rows, models)
    run.save_json("results.json", results)
    for w in results["warnings"]:
        run.log("WARNING: " + w)
    run.log("\n%s done -> %s" % (config.STEP1, run.dir))


def _stats(xs):
    xs = list(xs)
    if not xs:
        return None
    return {"n": len(xs), "mean": statistics.mean(xs), "min": min(xs), "max": max(xs),
            "sd": statistics.pstdev(xs), "share_zero": sum(x == 0 for x in xs) / len(xs)}


def summary(run, args, records, rows, models):
    D = attribution.DIMS
    labelled = [e for e in rows if e["r"]]
    G = {"goal": _stats(r["rl"]["G"]["goal"] for r in records),
         "knowledge": _stats(r["rl"]["G"]["knowledge"] for r in records),
         "relationship": _stats(v for r in records
                                for v in r["rl"]["G"]["relationship"].values())}
    by_role = {}
    for role in ("chair", "other"):
        xs = [e for e in labelled if e["role"] == role]
        by_role[role] = {"actions": len(xs),
                         "r": {d: _stats(e["r"][d] for e in xs) for d in D},
                         "A": {d: _stats(e["A"][d] for e in xs) for d in D}}
    revealing = [e for e in labelled if e["role"] == "other" and '"reveal": ["' in e["target"]]
    # how evenly does the reward spread inside one meeting? (finding F1)
    spread = collections.defaultdict(list)
    for e in labelled:
        spread[e["uid_episode"]].append(e["r"]["knowledge"] + e["r"]["goal"])
    flat = sum(1 for xs in spread.values() if max(xs) - min(xs) < 1e-9) / max(1, len(spread))
    judge_missing = sum(len(r["rl"]["judge_missing"]) for r in records)
    participants = sum(r["num_agents"] for r in records)
    attr_missing = sum(len(c["missing"]) for r in records
                       for c in r["rl"]["attribution_calls"])
    results = {
        "step": config.STEP1, "episode_llm": args.episode_llm or args.llm,
        "judge_llm": args.judge_llm or args.episode_llm or args.llm,
        "attribution": args.attribution, "label_settlement": args.label_settlement,
        "n_episodes": len(records), "n_scenarios": len({r["uid"] for r in records}),
        "episodes": {"metrics": metrics.summarise(records),
                     "info_metrics": info_metrics.summarise(records),
                     "behaviour": evaluate.behaviour(records),
                     "model_output_problems": evaluate.problems(records)},
        "G": G,
        "actions": {"all": len(rows), "labelled": len(labelled),
                    "unlabelled_settlements": sum(e["kind"] == "settle" and not e["r"]
                                                  for e in rows),
                    "by_role": by_role,
                    "participant_turns_that_revealed": len(revealing),
                    "mean_knowledge_reward_when_revealing":
                        statistics.mean(e["r"]["knowledge"] for e in revealing)
                        if revealing else None},
        "meetings_with_flat_goal_and_knowledge_reward": flat,
        "judge": {"participants": participants, "not_scored": judge_missing},
        "attribution_scores_missing": attr_missing,
        "llm_calls": {"meeting": sum(r["summary"]["llm_calls"] for r in records),
                      "judge": len(records),
                      "attribution": sum(len(r["rl"]["attribution_calls"]) for r in records)},
        "usage": {k: m.usage() for k, m in models.items() if hasattr(m, "usage")},
    }
    warnings = []
    if participants and judge_missing / participants > 0.05:
        warnings.append("the judge did not score %.0f%% of the participants (scored 0)"
                        % (100 * judge_missing / participants))
    if G["relationship"] and G["relationship"]["sd"] < 0.5:
        warnings.append("relationship scores hardly vary (sd %.2f): that dimension adds "
                        "little but a per-participant offset" % G["relationship"]["sd"])
    if flat > 0.3:
        warnings.append("%.0f%% of the episodes give every action the same goal+knowledge "
                        "reward (nothing needed reached the record, or no check passed)"
                        % (100 * flat))
    for d in ("goal", "knowledge"):
        z = _stats(e["r"][d] for e in labelled)
        if z and z["share_zero"] > 0.8:
            warnings.append("%.0f%% of the labelled actions have %s reward 0"
                            % (100 * z["share_zero"], d))
    results["warnings"] = warnings

    run.log("")
    run.log(metrics.format_table(results["episodes"]["metrics"], "episodes"))
    run.log("G: %s" % {d: round(G[d]["mean"], 3) for d in D if G[d]})
    run.log("labelled actions: %d of %d" % (len(labelled), len(rows)))
    runlog.plot_bars(run.path("rewards_by_dimension.png"),
                     "Reward per action, mean by role (step 1)", "r", list(D),
                     {role: [by_role[role]["r"][d]["mean"] if by_role[role]["r"][d] else 0.0
                             for d in D] for role in by_role})
    bins = [i / 10 for i in range(11)]
    for d in ("goal", "knowledge"):
        xs = [r["rl"]["G"][d] for r in records]
        counts = [sum(bins[i] <= x < bins[i + 1] or (i == 9 and x == 1.0) for x in xs)
                  for i in range(10)]
        runlog.plot_bars(run.path("episode_scores_%s.png" % d),
                         "Episode %s score G (%d episodes)" % (d, len(xs)), "episodes",
                         ["%.1f-%.1f" % (bins[i], bins[i + 1]) for i in range(10)],
                         {d: counts})
    turns = list(range(1, 13))
    runlog.plot_lines(run.path("coverage_by_turn.png"),
                      "Needed facts on the record, turn by turn (episodes)", "turn",
                      "share of the needed facts",
                      {"episodes": (turns, info_metrics.coverage_by_turn(records))})
    return results


if __name__ == "__main__":
    main()
