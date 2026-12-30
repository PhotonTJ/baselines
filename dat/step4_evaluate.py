"""STEP 4 of 4 - one row of the table on the full test set (335 meetings).

    python step4_evaluate.py --arm dat --rl_run dat --checkpoint valid --split test --chair_temperature -1 --temperature 0.8 --top_p 0.95 --top_k 20 --advisor_max_tokens 160 --chair_max_tokens 96 --settle_max_tokens 768 --seed 1
    python step4_evaluate.py --arm selfclone --rl_run dat --split test --seed 1
    python step4_evaluate.py --arm unsteered --split test --seed 1

Rows (paper Table 1, decision D11):
    dat         the clone plus the RL head of --checkpoint: `valid` = the one step 3 chose
                (decision D9), `last` = the last one (the paper), or a name (rl_step300)
    selfclone   the stage-1 prefix alone
    unsteered   the frozen model, no prefix

Writes runs/step4_evaluate/<run_name>/ (default <arm>_<rl run>; "unsteered"):
    results.json  conversations.json  turns.json  paper_table.txt  info_metrics.json
    by_domain.png  by_participants.png  coverage_by_turn.png  rows.png  info_metrics.png
    config.json  log.txt
"""
import json
import os

import config
import evaluate
import planner as planner_mod
import runlog
import steering


def selected(rl_dir, valid_run):
    """The checkpoint step 3 chose for this RL run. -> (name, step-3 folder)"""
    path = runlog.find_run(config.HERE, config.STEP3, valid_run or os.path.basename(rl_dir))
    with open(os.path.join(path, "results.json"), encoding="utf-8") as f:
        res = json.load(f)
    if os.path.basename(res["rl_run"]) != os.path.basename(os.path.abspath(rl_dir)):
        raise SystemExit("%s validated the RL run %s, not %s" % (path, res["rl_run"], rl_dir))
    if not res["complete"] and not valid_run:
        raise SystemExit("%s did not play the whole valid split; run step 3 in full, or name "
                         "it with --valid_run to use it anyway" % path)
    return res["selected"], path


def main():
    ap = config.parser(__doc__.split("\n\n")[0], ["model", "meeting", "play"])
    ap.set_defaults(llm="")
    g = ap.add_argument_group("step 4")
    g.add_argument("--arm", default="dat", choices=["dat", "selfclone", "unsteered"])
    g.add_argument("--rl_run", default="latest", help="a step-2 run, or 'latest'")
    g.add_argument("--checkpoint", default="valid",
                   help="--arm dat: valid (step 3's choice) | last | a checkpoint's name")
    g.add_argument("--valid_run", default="",
                   help="the step-3 run to read the choice from (default: the one named like "
                        "the RL run)")
    g.add_argument("--split", default="test", choices=config.SPLITS)
    args = config.parse(ap)

    plan, rl_dir, checkpoint, valid_dir, head, warnings = None, None, None, None, None, []
    if args.arm != "unsteered":
        rl_dir = runlog.find_run(config.HERE, config.STEP2, args.rl_run)
        if args.arm == "dat":
            with open(os.path.join(rl_dir, "results.json"), encoding="utf-8") as f:
                rl = json.load(f).get("rl")
            if not rl:
                raise SystemExit("%s only collected a buffer, it holds no RL head" % rl_dir)
            have = [c["name"] for c in rl["checkpoints"]]
            if args.checkpoint == "valid":
                checkpoint, valid_dir = selected(rl_dir, args.valid_run)
            else:
                checkpoint = have[-1] if args.checkpoint == "last" else args.checkpoint
            if checkpoint not in have:
                raise SystemExit("%s has no checkpoint %s (it has %s)"
                                 % (rl_dir, checkpoint, ", ".join(have)))
            head = os.path.join(rl_dir, "checkpoints", checkpoint)
        plan = planner_mod.load(os.path.join(rl_dir, "planner"), head=head)
        args.llm = config.planner_llm(args, plan)
        default_name = "%s_%s" % (args.arm, os.path.basename(rl_dir))
    else:
        args.llm = args.llm or config.LLM
        default_name = "unsteered"
    cfg = config.as_dict(args)
    cfg.update(rl_run_dir=rl_dir, checkpoint_played=checkpoint)
    run = runlog.Run(config.HERE, config.STEP4, args.run_name or default_name, cfg)
    steerer = steering.make(args.llm, args)
    if plan is not None:
        note = planner_mod.check_fits(plan, steerer)
        warnings += [note] if note else []
        plan.to(steerer.device)
    if args.arm == "dat":
        run.log("DAT: checkpoint %s of %s (%s)" % (
            checkpoint, rl_dir, "chosen on valid by %s" % valid_dir if valid_dir
            else "--checkpoint %s" % args.checkpoint))
    scenarios = evaluate.scenarios_for(args.split, args.limit)
    store = runlog.Conversations(run)
    if not store.records and os.path.exists(run.path("conversations.json")):
        store.records = run.load_json("conversations.json")

    name = {"dat": "DAT (%s)" % checkpoint, "selfclone": "Self-clone",
            "unsteered": "Unsteered (%s)" % args.llm}[args.arm]
    records = evaluate.play_row(run, store, scenarios, args.arm, args, steerer, plan,
                                "rl" if args.arm == "dat" else "clone")
    store.finalise()
    per_row, _ = evaluate.write(run, {args.arm: records}, {args.arm: name}, args.split)
    warnings += evaluate.warnings_for(per_row)
    if args.chair_temperature >= 0:
        warnings.append("the chair is decoded at temperature %g; the other baselines' rows are "
                        "sampled at the shared %g" % (args.chair_temperature, args.temperature))
    if args.split == "all":
        warnings.append("--split all includes train and valid scenarios")
    if args.llm in ("mock", "tiny"):
        warnings.append("--llm %s is a test model: the numbers mean nothing" % args.llm)
    results = dict(per_row[args.arm], step=config.STEP4, arm=args.arm, name=name,
                   split=args.split, llm=args.llm, rl_run=rl_dir, checkpoint=checkpoint,
                   chosen_by=valid_dir, planner=plan.meta if plan is not None else None,
                   chair_temperature=args.chair_temperature, n_scenarios=len(scenarios),
                   warnings=warnings)
    run.save_json("results.json", results)
    for w in warnings:
        run.log("WARNING: " + w)
    run.log("\n%s done -> %s" % (config.STEP4, run.dir))


if __name__ == "__main__":
    main()
