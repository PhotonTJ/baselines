"""STEP 4 of 4 - the full test set, one row per run.

    python step4_evaluate.py --arm student --train_run dsi --split test --student_temperature 0 --temperature 0.8 --top_p 0.95 --top_k 20 --advisor_max_tokens 160 --chair_max_tokens 96 --settle_max_tokens 768 --sdiv auto --sdiv_alpha 10 --seed 1

--arm student     (default) the trained adapters of --train_run (its student/ folder),
                  with the shared prompts and nothing else
--arm untrained   the base model (--llm), decoded the same way: the row to compare with
--arm teacher     the expert with strategy injection left on (--corpus dsi | nsi | ssi |
                  raw, and every method setting of step 1). A reference for what the
                  corpus was made of, not a method: with --signal exact the strategy is
                  picked from the answer key.

--train_run   a finished step-2 run (dsi, raw, nsi, ssi, ...) or 'latest'. Who the student
              plays (every participant, or the chair) is read from its checkpoint.
--who         for --arm untrained only: which participants are decoded like the student
              (default all). Give the same value the student was trained with.

--split test   (default) 335 meetings = 135 seen + 200 unseen
--split all | valid | test_seen | test_unseen | train

The run is named <arm> (untrained), <arm>_<train run> (student) or teacher_<corpus>
unless --run_name is given. `python compare.py --runs untrained student_raw student_dsi
--baseline untrained` then compares the rows scenario by scenario.

Writes runs/step4_evaluate/<run_name>/:
    results.json         Pass Rate, Solved, Content, Prov., Turns - total, seen, unseen,
                         per domain, per number of participants; the information metrics;
                         S_div; format problems; calls
    conversations.json   every meeting turn by turn
    turns.json           every spoken turn next to its meeting's score, for quoting
    paper_table.txt      the row to paste into the table
    info_metrics.json
    by_domain.png  by_participants.png  coverage_by_turn.png  rows.png  info_metrics.png
    config.json  log.txt
"""
import os

import config
import evaluate
import llm as llm_mod
import runlog
import sdiv
import strategy
import student as student_mod


def main():
    ap = config.parser(__doc__.split("\n\n")[0],
                       ["model", "meeting", "student", "expert", "method"])
    g = ap.add_argument_group("step 4")
    g.add_argument("--arm", default="student", choices=["student", "untrained", "teacher"])
    g.add_argument("--train_run", default="latest",
                   help="--arm student: a step-2 run name (or folder), or 'latest'")
    g.add_argument("--adapter", default="",
                   help="--arm student: a checkpoint folder to use instead of the run's "
                        "student/ (for example runs/step2_train/dsi/checkpoints/final)")
    g.add_argument("--corpus", default="dsi", choices=list(strategy.MODES),
                   help="--arm teacher: what the expert is given")
    g.add_argument("--split", default="test", choices=config.SPLITS)
    args = config.parse(ap)
    cfg = config.as_dict(args)

    meta, source = None, None
    if args.arm == "student":
        if args.adapter:
            path = args.adapter
        else:
            source = runlog.find_run(config.HERE, config.STEP2, args.train_run)
            path = os.path.join(source, "student")
        meta = student_mod.read_meta(path)
        cfg["adapter"] = path
        default_name = "student_%s" % (os.path.basename(source) if source
                                       else os.path.basename(os.path.normpath(path)))
    elif args.arm == "teacher":
        default_name = "teacher_%s" % args.corpus
    else:
        default_name = "untrained"
    run = runlog.Run(config.HERE, config.STEP4, args.run_name or default_name, cfg)
    scenarios = evaluate.scenarios_for(args.split, args.limit)
    embed = sdiv.embedder(args.sdiv, run.log)
    store = runlog.Conversations(run)
    if not store.records and os.path.exists(run.path("conversations.json")):
        store.records = run.load_json("conversations.json")

    warnings, row = [], args.arm
    if args.arm == "student":
        learner = student_mod.load(path, args)
        who = meta["who"]
        name = "SOTOPIA-Omega (%s corpus, %s)" % (
            meta["corpus"], "every participant" if who == "all" else "chair only")
        run.log("student from %s: corpus '%s', expert %s, plays %s"
                % (path, meta["corpus"], meta.get("expert_llm"),
                   "every participant" if who == "all" else "the chair only"))
        records = evaluate.play_row(run, store, scenarios, row, args, learner.base_view(),
                                    who, model=learner, embed=embed)
        if learner.kind == "stub":
            warnings.append("scripted stand-in: this is the scripted model, not a student")
        if who == "all":
            warnings.append("the student plays EVERY participant, so this row is not "
                            "comparable with baselines that change only the chair (PPDPP, "
                            "EPO); a --who chair corpus gives that row")
    elif args.arm == "untrained":
        if args.llm == "tiny":             # the smoke test's small random model
            base = student_mod.Student("tiny", args).base_view()
        else:
            base = llm_mod.make_llm(args.llm, args.llm_dtype, args.llm_device_map)
        who = args.who
        name = "Untrained (%s)" % args.llm
        records = evaluate.play_row(run, store, scenarios, row, args, base, who,
                                    model=base, embed=embed)
    else:
        expert = llm_mod.make_llm(args.expert_llm, args.llm_dtype, args.llm_device_map,
                                  role="EXPERT")
        who = args.who
        name = "Teacher: %s with %s" % (args.expert_llm, strategy.NAMES[args.corpus])
        records = evaluate.play_row(run, store, scenarios, row, args, None, who,
                                    expert=expert, embed=embed)
        warnings.append("the teacher row is a reference, not a method: another model, "
                        "extra calls%s" % (", and the strategy is picked from the answer "
                                           "key (--signal exact)"
                                           if args.corpus == "dsi" and args.signal == "exact"
                                           else ""))
    store.finalise()
    if args.student_temperature >= 0 and args.arm != "teacher":
        warnings.append("decoded at temperature %g for %s; the other baselines' rows are "
                        "sampled at the shared 0.8 (--student_temperature -1 gives that)"
                        % (args.student_temperature,
                           "every participant" if who == "all" else "the chair"))
    if args.split == "all":
        warnings.append("--split all includes train and valid scenarios")

    per_row, _ = evaluate.write(run, {row: records}, {row: name}, args.split)
    warnings += evaluate.warnings_for(per_row)
    results = dict(per_row[row], step=config.STEP4, arm=args.arm, name=name,
                   split=args.split, who=who, student=meta, llm=args.llm,
                   student_temperature=args.student_temperature,
                   n_scenarios=len(scenarios), warnings=warnings)
    if args.arm == "teacher":
        turns = [t["omega"] for r in records for t in r["transcript"]
                 if (t.get("omega") or {}).get("eligible")]
        results["injection"] = {
            "corpus": args.corpus, "signal": args.signal, "eligible_actions": len(turns),
            "strategy_mix": {k: sum(1 for t in turns if t["strategy"] == k)
                             for k in ("nsc", "ssi", "nsi")},
            "extra_calls": sum(r["summary"]["aux_calls"] for r in records),
            "expert_usage": expert.usage() if hasattr(expert, "usage") else None}
    run.save_json("results.json", results)
    for w in warnings:
        run.log("WARNING: " + w)
    run.log("\n%s done -> %s" % (config.STEP4, run.dir))


if __name__ == "__main__":
    main()
