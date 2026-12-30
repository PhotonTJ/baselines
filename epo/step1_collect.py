"""STEP 1 of 4 - play the training meetings with the strategist advising the chair.

    python step1_collect.py --llm Qwen/Qwen3-8B --strategist Qwen/Qwen3-8B --rollouts 4 --strategy_temperature 0.7 --temperature 0.8 --top_p 0.95 --top_k 20 --seed 1

Every train scenario is played --rollouts times. At each chair turn the strategist writes
one strategy; the chair is told it and the meeting goes on. Nothing is learned here: this
step produces the trajectories that step 2 judges and step 3 trains on.

--round 1 (default)  the strategist is the untrained model.
--round 2, 3, ...    the strategist is the one trained in the previous round (the newest
                     finished step-3 run, or --train_run). This is EPO's iterative
                     self-play, with the simulated participants as the other side.

Writes runs/step1_collect/<run_name>/:
    conversations.json      every meeting turn by turn: who spoke, the text, the raw model
                            output, the facts put on the record, the strategy given at
                            each chair turn, the settlement, each check's pass/fail; and
                            the strategist's own conversation (under "epo")
    results.json            scores of the collected meetings, what the strategies look like
    score_distribution.png, strategy_lengths.png
"""
import collections
import os

import config
import data
import episode
import evaluate
import llm as llm_mod
import metrics
import runlog
import strategist as strat_mod


def main():
    ap = config.parser(__doc__.split("\n\n")[0])
    g = ap.add_argument_group("step 1")
    g.add_argument("--round", type=int, default=1,
                   help="1 = collect with the untrained strategist; N > 1 = with the "
                        "strategist trained in round N-1")
    g.add_argument("--rollouts", type=int, default=4,
                   help="meetings played per train scenario. chosen: 4, which gives 2880 "
                        "meetings and about 250 optimiser steps (the paper has about 459)")
    g.add_argument("--train_run", default="latest",
                   help="round > 1: the step-3 run whose strategist collects")
    args = ap.parse_args()

    cfg = config.as_dict(args)
    checkpoint = None
    if args.round > 1:
        train_dir = runlog.find_run(config.HERE, config.STEP3, args.train_run)
        checkpoint = os.path.join(train_dir, "strategist")
    cfg["strategist_checkpoint"] = checkpoint
    run = runlog.Run(config.HERE, config.STEP1, args.run_name, cfg)
    mcfg = config.meeting_config(args)

    scenarios = data.load("train")
    if args.limit:
        scenarios = scenarios[:args.limit]
    llm = llm_mod.make_llm(args.llm, args.llm_dtype, args.llm_device_map,
                           **strat_mod.engine_for(checkpoint, args))
    if checkpoint:
        strategist = strat_mod.load(checkpoint, args, llm)
    else:
        strategist = strat_mod.untrained(args.strategist, args, llm)

    store = runlog.Conversations(run)
    done = store.keys()
    # rollout by rollout, so an interrupted run has covered every scenario evenly
    jobs = [{"key": "%s#%d" % (s["uid"], k), "scenario": s, "rollout": k}
            for k in range(args.rollouts) for s in scenarios]
    todo = [j for j in jobs if j["key"] not in done]
    run.log("step 1 (round %d): %d scenarios x %d rollouts = %d meetings (%d already done)"
            % (args.round, len(scenarios), args.rollouts, len(jobs), len(jobs) - len(todo)))
    run.log("strategist: %s" % strategist.label)
    count = [len(jobs) - len(todo)]

    def one(job):
        return episode.run_episode(job["scenario"], llm, mcfg, strategist,
                                   settle_strategy=not args.no_settle_strategy)

    def finished(job, record):
        record["key"], record["rollout"], record["round"] = \
            job["key"], job["rollout"], args.round
        store.add(record)
        count[0] += 1
        s = record["summary"]
        run.log("[%d/%d] %s  pass %.2f  solved %d  revealed %d/%d  strategies: %s"
                % (count[0], len(jobs), job["key"], s["checks_frac"], s["success"],
                   s["required_revealed"], s["required_reveals"],
                   " | ".join(st["strategy"] or "(none)" for st in record["epo"]["steps"])))

    episode.run_many(todo, one, config.workers(args, llm, strategist, run), finished,
                     seed=(args.seed, "collect", args.round))

    records = store.records
    scores = [r["epo"]["score"] for r in records]
    edges = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    labels = ["0"] + ["%.1f-%.1f" % (a, b) for a, b in zip(edges, edges[1:])] + ["1"]
    hist = collections.Counter()
    for x in scores:
        if x <= 0:
            hist["0"] += 1
        elif x >= 1:
            hist["1"] += 1
        else:
            hist[next(lab for lab, b in zip(labels[1:-1], edges[1:]) if x <= b)] += 1
    stats = episode.strategy_stats(records)
    words = collections.Counter(min(st["words"], 21) for r in records
                                for st in r["epo"]["steps"])

    warnings = []
    n = max(1, len(records))
    if hist["0"] / n > 0.5:
        warnings.append("%.0f%% of the meetings scored 0. Such a meeting gives its "
                        "strategies no reward unless the judge names one."
                        % (100 * hist["0"] / n))
    if stats.get("followed_format", 1) < 0.9:
        warnings.append("only %.0f%% of the strategist's replies used the 'Strategy: ...' "
                        "format" % (100 * stats["followed_format"]))
    if stats.get("empty", 0) > 0.05:
        warnings.append("%.0f%% of the strategies were empty" % (100 * stats["empty"]))
    if stats.get("over_10_words", 0) > 0.5:
        warnings.append("%.0f%% of the strategies are longer than the 10 words the prompt "
                        "asks for" % (100 * stats["over_10_words"]))

    results = {
        "round": args.round, "llm": args.llm, "strategist": strategist.label,
        "strategist_checkpoint": checkpoint,
        "n_scenarios": len(scenarios), "rollouts": args.rollouts,
        "n_meetings": len(records),
        "metrics": metrics.summarise(records),
        "score_histogram": {lab: hist[lab] for lab in labels},
        "mean_score": round(sum(scores) / n, 4),
        "strategies": stats,
        "model_output_problems": evaluate.problems(records),
        "llm_calls": sum(r["summary"]["llm_calls"] for r in records),
        "strategist_calls": sum(len(r["epo"]["steps"]) for r in records),
        "warnings": warnings,
    }
    store.finalise()
    runlog.plot_bars(run.path("score_distribution.png"),
                     "Round %d: score of the collected meetings" % args.round, "meetings",
                     labels, {"meetings": [hist[lab] for lab in labels]})
    lengths = [str(i) if i <= 20 else ">20" for i in range(0, 22)]
    runlog.plot_bars(run.path("strategy_lengths.png"),
                     "Round %d: words per strategy (the prompt asks for 10 at most)"
                     % args.round, "strategies", lengths,
                     {"strategies": [words[i] for i in range(0, 22)]})
    run.save_json("results.json", results)

    run.log("")
    run.log(metrics.format_table(results["metrics"], "collected (train)"))
    run.log("\nscore histogram: %s" % results["score_histogram"])
    run.log("strategies: %s" % {k: v for k, v in stats.items() if k != "most_common"})
    for w in warnings:
        run.log("WARNING: " + w)
    run.log("\nstep 1 done -> %s" % run.dir)


if __name__ == "__main__":
    main()
