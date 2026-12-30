"""STEP 4 of 4 - the full test set, one row per run.

    python step4_evaluate.py --arm grpo --train_run sotopia_rl --split test --who all --student_temperature 0 --temperature 0.8 --top_p 0.95 --top_k 20 --advisor_max_tokens 160 --chair_max_tokens 96 --settle_max_tokens 768 --seed 1

The paper's rows (decision R12):
    --arm untrained   the base model (--llm), decoded like the policy
    --arm bc          the behaviour-cloned policy of --train_run (its bc/, or its --bc_from)
    --arm grpo        the GRPO policy of --train_run (its grpo/: the last epoch). With
                      --train_run sotopia_rl this is the Sotopia-RL row; with goal_rl the
                      Goal-RL row
    --arm teacher     the model that played the episodes (--episode_llm, default --llm),
                      every participant sampled as in step 1. With the episodes played by
                      Qwen3-8B itself (decision R3) this is the untrained model SAMPLED
                      instead of greedy - the same weights; it is kept as the paper's
                      "expert" reference row

--adapter FOLDER   use another checkpoint (e.g. runs/step2_train/sotopia_rl/checkpoints/
                   grpo_epoch1) - report it if you do.
The run is named <arm>_<train run> (untrained, teacher: <arm>) unless --run_name is given.
`python compare.py --runs untrained bc_sotopia_rl grpo_sotopia_rl grpo_goal_rl --baseline
untrained` then compares the rows scenario by scenario.

Writes runs/step4_evaluate/<run_name>/:
    results.json  conversations.json  turns.json  paper_table.txt  info_metrics.json
    by_domain.png  by_participants.png  coverage_by_turn.png  rows.png  info_metrics.png
    config.json  log.txt
"""
import os

import config
import evaluate
import llm as llm_mod
import runlog
import step3_validate
import student as student_mod


def main():
    ap = config.parser(__doc__.split("\n\n")[0], ["model", "meeting", "student"])
    g = ap.add_argument_group("step 4")
    g.add_argument("--arm", default="grpo", choices=["grpo", "bc", "untrained", "teacher"])
    g.add_argument("--train_run", default="latest",
                   help="--arm bc | grpo: a step-2 run name (or folder), or 'latest'")
    g.add_argument("--adapter", default="", help="a checkpoint folder to use instead")
    g.add_argument("--episode_llm", default="",
                   help="--arm teacher: who played the episodes ('' = --llm)")
    g.add_argument("--split", default="test", choices=config.SPLITS)
    args = config.parse(ap)
    cfg = config.as_dict(args)

    path, source = None, None
    if args.arm in ("bc", "grpo"):
        if args.adapter:
            path = args.adapter
        else:
            source = runlog.find_run(config.HERE, config.STEP2, args.train_run)
            if args.arm == "grpo":
                path = os.path.join(source, "grpo")
            else:
                rows, _ = step3_validate.rows_of(source)
                path = dict(rows).get("bc")
            if not path or not os.path.exists(os.path.join(path, student_mod.META)):
                raise SystemExit("%s has no %s policy" % (source, args.arm))
        cfg["adapter"] = path
        default_name = "%s_%s" % (args.arm, os.path.basename(source) if source
                                  else os.path.basename(os.path.normpath(path)))
    else:
        default_name = args.arm
    run = runlog.Run(config.HERE, config.STEP4, args.run_name or default_name, cfg)
    scenarios = evaluate.scenarios_for(args.split, args.limit)
    store = runlog.Conversations(run)
    if not store.records and os.path.exists(run.path("conversations.json")):
        store.records = run.load_json("conversations.json")

    warnings, row, meta = [], args.arm, None
    if path:
        meta = student_mod.read_meta(path)
        learner = student_mod.load_policy(path, args)
        w = meta.get("weights") or {}
        kind = "BC" if args.arm == "bc" else             "Sotopia-RL" if w and len(set(w.values())) == 1 else             "Goal-RL" if w == {"goal": 1.0, "knowledge": 0.0, "relationship": 0.0} else             "RL (weights %s)" % ",".join("%g" % w[d] for d in sorted(w))
        name = "%s (%s)" % (kind, os.path.basename(source) if source else path)
        run.log("policy from %s (base %s, weights %s)" % (path, meta["base"],
                                                          meta.get("weights")))
        records = evaluate.play_row(run, store, scenarios, row, args, learner.base_view(),
                                    args.who, model=learner.view("policy"))
        if learner.kind == "stub":
            warnings.append("scripted stand-in: this is the scripted model, not a policy")
    elif args.arm == "untrained":
        base = step3_validate.untrained(args)
        name = "Untrained (%s)" % args.llm
        records = evaluate.play_row(run, store, scenarios, row, args, base, args.who,
                                    model=base)
    else:
        spec = args.episode_llm or args.llm
        teacher = step3_validate.untrained(args) if spec == args.llm else \
            llm_mod.make_llm(spec, args.llm_dtype, args.llm_device_map, role="EPISODES")
        name = "Teacher: %s, sampled" % spec
        records = evaluate.play_row(run, store, scenarios, row, args, teacher, args.who,
                                    teacher=True)
        if spec == args.llm:
            warnings.append("the teacher is the untrained model sampled at --temperature "
                            "%g instead of greedy: the same weights (decision R3)"
                            % args.temperature)
    store.finalise()
    if args.arm != "teacher":
        if args.who == "all":
            warnings.append("the policy plays EVERY participant (decision R2), so this row "
                            "is not comparable with baselines that change only the chair "
                            "(PPDPP, EPO); --who chair gives that row")
        if args.student_temperature >= 0:
            warnings.append("decoded at temperature %g; the other baselines' rows are "
                            "sampled at the shared 0.8 (--student_temperature -1 gives that)"
                            % args.student_temperature)
    if args.split == "all":
        warnings.append("--split all includes train and valid scenarios")

    per_row, _ = evaluate.write(run, {row: records}, {row: name}, args.split)
    warnings += evaluate.warnings_for(per_row)
    results = dict(per_row[row], step=config.STEP4, arm=args.arm, name=name,
                   split=args.split, who=args.who, policy=meta, adapter=path, llm=args.llm,
                   student_temperature=args.student_temperature,
                   n_scenarios=len(scenarios), warnings=warnings)
    run.save_json("results.json", results)
    for w in warnings:
        run.log("WARNING: " + w)
    run.log("\n%s done -> %s" % (config.STEP4, run.dir))


if __name__ == "__main__":
    main()
