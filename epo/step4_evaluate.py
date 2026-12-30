"""STEP 4 of 4 - run the trained strategist on the whole test set and write the paper numbers.

    python step4_evaluate.py --llm Qwen/Qwen3-8B --policy rl --split test --strategy_temperature 0.7 --seed 1

Scores come from the dataset's own executable checks (verifier.py), the same grader every
baseline and the main method are scored by. The strategist samples at temperature 0.7, as
in the paper's evaluation (--strategy_temperature 0 makes it greedy).

--policy   rl     the strategist trained in step 3 (the EPO baseline)
           base   the untrained strategist: same prompts, no training (the paper's
                  "EPO w/o RL" row). Report it next to rl.
           none   no strategist: the chair gets no strategy (the control; the same
                  protocol as the no-planner control of the other baselines)
--split    test (335 = 135 seen + 200 unseen)  |  test_seen  |  test_unseen  |  valid  |
           train  |  all (the entire dataset, 1100)

Writes runs/step4_evaluate/<run_name>/:
    results.json         Pass Rate / Solved / Content / Prov. / Turns for seen, unseen and
                         total, by domain and by meeting size; what the strategies look like
    conversations.json   every meeting, turn by turn, with the strategy at each chair turn,
                         the settlement and each check
    strategies.json      every strategy written, with its meeting and turn (for quoting)
    paper_table.txt      the row to paste into the table
    by_domain.png, by_participants.png
"""
import os

import config
import data
import episode
import evaluate
import llm as llm_mod
import metrics
import runlog
import strategist as strat_mod

NAMES = {"rl": "EPO", "base": "EPO (untrained strategist)", "none": "No strategist"}


def main():
    ap = config.parser(__doc__.split("\n\n")[0])
    g = ap.add_argument_group("step 4")
    g.add_argument("--policy", default="rl", choices=["rl", "base", "none"])
    g.add_argument("--split", default="test",
                   choices=["test", "test_seen", "test_unseen", "valid", "train", "all"])
    g.add_argument("--train_run", default="latest", help="a step-3 run name, or 'latest'")
    args = ap.parse_args()

    cfg = config.as_dict(args)
    checkpoint = None
    if args.policy == "rl":
        checkpoint = os.path.join(
            runlog.find_run(config.HERE, config.STEP3, args.train_run), "strategist")
    cfg["strategist_checkpoint"] = checkpoint
    run = runlog.Run(config.HERE, config.STEP4, args.run_name, cfg)

    scenarios = data.load(args.split)
    if args.limit:
        scenarios = scenarios[:args.limit]
    llm = llm_mod.make_llm(args.llm, args.llm_dtype, args.llm_device_map,
                           **(strat_mod.engine_for(checkpoint, args)
                              if args.policy != "none" else {}))
    if args.policy == "rl":
        strategist = strat_mod.load(checkpoint, args, llm)
    elif args.policy == "base":
        strategist = strat_mod.untrained(args.strategist, args, llm)
    else:
        strategist = None

    store = runlog.Conversations(run)
    run.log("step 4: policy %s, split %s" % (args.policy, args.split))
    records = evaluate.play(run, store, scenarios, llm, strategist, args, args.split)
    order = {s["uid"]: i for i, s in enumerate(scenarios)}
    records.sort(key=lambda r: order[r["uid"]])
    store.records = records

    summary = metrics.summarise(records)
    name = NAMES[args.policy]
    stats = episode.strategy_stats(records)
    results = {
        "policy": args.policy, "method": name, "split": args.split, "llm": args.llm,
        "strategist": getattr(strategist, "label", None),
        "strategist_checkpoint": checkpoint,
        "strategy_temperature": args.strategy_temperature if strategist else None,
        "n_meetings": len(records),
        "metrics": summary,
        "strategies": stats,
        "model_output_problems": evaluate.problems(records),
        "llm_calls": sum(r["summary"]["llm_calls"] for r in records),
        "strategist_calls": sum(len(r["epo"]["steps"]) for r in records),
    }
    with open(run.path("paper_table.txt"), "w", encoding="utf-8") as f:
        f.write(evaluate.paper_table(summary, name))
    run.save_json("strategies.json", [
        {"uid": r["uid"], "domain": r["domain"], "eval_group": r["eval_group"],
         "turn": st["turn"], "turn_kind": st["kind"], "strategy": st["strategy"],
         "raw": st["raw"], "meeting_pass_rate": r["summary"]["checks_frac"]}
        for r in records for st in r["epo"]["steps"]])

    store.finalise()
    domains = list(summary["by_domain"])
    runlog.plot_bars(run.path("by_domain.png"), "%s: by domain" % name, "score", domains, {
        "pass rate": [summary["by_domain"][d]["pass_rate"] for d in domains],
        "solved": [summary["by_domain"][d]["solved"] for d in domains]})
    sizes = list(summary["by_participants"])
    runlog.plot_bars(run.path("by_participants.png"), "%s: by number of participants" % name,
                     "score", sizes, {
        "pass rate": [summary["by_participants"][k]["pass_rate"] for k in sizes],
        "solved": [summary["by_participants"][k]["solved"] for k in sizes]})
    run.save_json("results.json", results)

    run.log("")
    run.log(metrics.format_table(summary, name))
    if strategist:
        run.log("\nstrategies: %s" % {k: v for k, v in stats.items() if k != "most_common"})
        run.log("most common: %s" % stats.get("most_common"))
    if results["model_output_problems"]:
        run.log("model output problems: %s" % results["model_output_problems"])
    run.log("\nstep 4 done -> %s" % run.dir)


if __name__ == "__main__":
    main()
