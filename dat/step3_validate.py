"""STEP 3 of 4 - play every RL checkpoint on the valid split and pick one (decision D9).

    python step3_validate.py --rl_run dat --split valid --chair_temperature -1 --temperature 0.8 --top_p 0.95 --top_k 20 --advisor_max_tokens 160 --chair_max_tokens 96 --settle_max_tokens 768 --seed 1

Rows: unsteered, selfclone, and every checkpoint of the RL run (rl_step150, rl_step300, ...),
all with the shared prompts and the same sampling seeds per scenario.

THE CHOICE: the RL checkpoint with the best pass rate on valid (a tie goes to the earlier
one). It is written to results.json as "selected", and step 4 plays it on the test set. Only
RL checkpoints can be chosen: when none beats the self-clone this is reported as a warning,
not hidden by falling back to the clone. The paper reports its last planner instead (step 4:
--checkpoint last).

Writes runs/step3_validate/<run_name>/ (default: <rl run>):
    results.json  conversations.json  turns.json  paper_table.txt  info_metrics.json
    rows.png  info_metrics.png  coverage_by_turn.png  checkpoints.png  by_domain_<row>.png ...
    config.json  log.txt
"""
import json
import os

import config
import evaluate
import planner as planner_mod
import runlog
import steering


def choose(checkpoints, pass_rate):
    """The checkpoint with the highest pass rate; on a tie the earliest."""
    return max(checkpoints, key=lambda c: (pass_rate[c["name"]], -c["step"]))["name"]


def main():
    ap = config.parser(__doc__.split("\n\n")[0], ["model", "meeting", "play"])
    ap.set_defaults(llm="")
    g = ap.add_argument_group("step 3")
    g.add_argument("--rl_run", default="latest", help="a step-2 run, or 'latest'")
    g.add_argument("--split", default="valid", choices=["valid", "train"],
                   help="the test splits are not offered: a checkpoint is chosen here")
    args = config.parse(ap)
    rl_dir = runlog.find_run(config.HERE, config.STEP2, args.rl_run)
    with open(os.path.join(rl_dir, "results.json"), encoding="utf-8") as f:
        rl = json.load(f).get("rl")
    if not rl:
        raise SystemExit("%s only collected a buffer; train on it first (--stages train "
                         "--buffer_run %s)" % (rl_dir, os.path.basename(rl_dir)))
    plan = planner_mod.load(os.path.join(rl_dir, "planner"))
    args.llm = config.planner_llm(args, plan)
    cfg = config.as_dict(args)
    cfg["rl_run_dir"] = rl_dir
    run = runlog.Run(config.HERE, config.STEP3, args.run_name or os.path.basename(rl_dir), cfg)
    steerer = steering.make(args.llm, args)
    note = planner_mod.check_fits(plan, steerer)
    plan.to(steerer.device)
    scenarios = evaluate.scenarios_for(args.split, args.limit)
    store = runlog.Conversations(run)
    if not store.records and os.path.exists(run.path("conversations.json")):
        store.records = run.load_json("conversations.json")

    tag = os.path.basename(rl_dir)
    by_row = {"unsteered": evaluate.play_row(run, store, scenarios, "unsteered", args, steerer),
              "selfclone": evaluate.play_row(run, store, scenarios, "selfclone", args, steerer,
                                             plan, "clone")}
    names = {"unsteered": "Unsteered (%s)" % args.llm, "selfclone": "Self-clone (%s)" % tag}
    for c in rl["checkpoints"]:
        plan.load_head(os.path.join(rl_dir, "checkpoints", c["name"]))
        by_row[c["name"]] = evaluate.play_row(run, store, scenarios, c["name"], args, steerer,
                                              plan, "rl")
        names[c["name"]] = "DAT %s (%s)" % (c["name"], tag)
    store.finalise()
    per_row, comparison = evaluate.write(run, by_row, names, args.split, baseline="selfclone")

    pass_rate = {r: per_row[r]["metrics"]["total"]["pass_rate"] for r in by_row}
    best = choose(rl["checkpoints"], pass_rate)
    steps = [0] + [c["step"] for c in rl["checkpoints"]]
    runlog.plot_lines(run.path("checkpoints.png"), "Pass rate on %s by RL checkpoint (0 = "
                      "self-clone)" % args.split, "critic step", "pass rate",
                      {"steered": (steps, [pass_rate["selfclone"]]
                                   + [pass_rate[c["name"]] for c in rl["checkpoints"]]),
                       "unsteered": (steps, [pass_rate["unsteered"]] * len(steps))})
    warnings = ([note] if note else []) + evaluate.warnings_for(per_row)
    if pass_rate[best] <= pass_rate["selfclone"]:
        warnings.append("no RL checkpoint beats the self-clone on %s (best %s %.3f, "
                        "self-clone %.3f)" % (args.split, best, pass_rate[best],
                                              pass_rate["selfclone"]))
    gap = comparison["selfclone" if "selfclone" in comparison else "unsteered"]["pass_rate"]
    if gap["n"] and (gap["ci95"][0] > 0 or gap["ci95"][1] < 0):
        warnings.append("the self-clone and the unsteered model differ beyond the 95%% "
                        "interval (unsteered minus self-clone %+.3f): the clone was asked to "
                        "change nothing" % gap["mean_difference"])
    if len(rl["checkpoints"]) > 1:
        warnings.append("the choice is made on %d meetings among %d checkpoints: its valid "
                        "score is optimistic, only the test score counts"
                        % (len(scenarios), len(rl["checkpoints"])))
    if args.split != "valid" or args.limit:
        warnings.append("not the whole valid split: step 4 will not use this choice unless "
                        "told to (--valid_run)")
    results = {"step": config.STEP3, "rl_run": os.path.abspath(rl_dir), "split": args.split,
               "complete": args.split == "valid" and not args.limit,
               "selected": best, "selected_pass_rate": pass_rate[best],
               "pass_rate_by_row": pass_rate, "chair_temperature": args.chair_temperature,
               "rows": per_row, "comparison_vs_selfclone": comparison,
               "n_scenarios": len(scenarios), "warnings": warnings}
    run.save_json("results.json", results)
    run.log("selected: %s (pass rate %.3f on %s)" % (best, pass_rate[best], args.split))
    for w in warnings:
        run.log("WARNING: " + w)
    run.log("\n%s done -> %s" % (config.STEP3, run.dir))


if __name__ == "__main__":
    main()
