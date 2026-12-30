"""STEP 3 of 4 - every checkpoint of a training run on the valid split.

    python step3_validate.py --train_run sotopia_rl --split valid --who all --student_temperature 0 --temperature 0.8 --top_p 0.95 --top_k 20 --advisor_max_tokens 160 --chair_max_tokens 96 --settle_max_tokens 768 --seed 1

Rows: the untrained model, the behaviour-cloned policy (bc/, or the --bc_from run's), and
every GRPO epoch checkpoint (checkpoints/grpo_epochN). All are played with the shared
prompts, the policy speaking for --who and decoded at --student_temperature.

Nothing is selected here (decision R12: the paper reports its final checkpoint, and step 4
uses grpo/ = the last epoch). This step shows whether GRPO moved the valid score at all,
and which epoch did best, before the test set is touched; step 4's --adapter can point at
another checkpoint if that is wanted, and the choice should then be reported.

Writes runs/step3_validate/<run_name>/ (default: <train run>):
    results.json  conversations.json  turns.json  paper_table.txt  info_metrics.json
    rows.png  info_metrics.png  coverage_by_turn.png  by_domain_<row>.png ...
    config.json  log.txt
"""
import json
import os

import config
import evaluate
import llm as llm_mod
import runlog
import student as student_mod


def rows_of(train_dir):
    """[(row, adapter folder)] of a step-2 run."""
    res = json.load(open(os.path.join(train_dir, "results.json"), encoding="utf-8"))
    out = []
    bc = os.path.join(train_dir, "bc") if os.path.isdir(os.path.join(train_dir, "bc")) \
        else res.get("bc_from")
    if bc:
        out.append(("bc", bc))
    for c in (res.get("grpo") or {}).get("checkpoints", []):
        out.append((c["name"], os.path.join(train_dir, "checkpoints", c["name"])))
    return out, res


def untrained(args):
    if args.llm == "tiny":
        return student_mod.Student("tiny", args).base_view()
    return llm_mod.make_llm(args.llm, args.llm_dtype, args.llm_device_map)


def main():
    ap = config.parser(__doc__.split("\n\n")[0], ["model", "meeting", "student"])
    g = ap.add_argument_group("step 3")
    g.add_argument("--train_run", default="latest", help="a step-2 run, or 'latest'")
    g.add_argument("--split", default="valid", choices=config.SPLITS)
    g.add_argument("--no_untrained", action="store_true", help="skip the untrained row")
    args = config.parse(ap)
    train_dir = runlog.find_run(config.HERE, config.STEP2, args.train_run)
    cfg = config.as_dict(args)
    cfg["train_run_dir"] = train_dir
    run = runlog.Run(config.HERE, config.STEP3, args.run_name or os.path.basename(train_dir),
                     cfg)
    rows, train_res = rows_of(train_dir)
    if not rows:
        raise SystemExit("%s has no bc/ and no GRPO checkpoint" % train_dir)
    first = student_mod.read_meta(rows[0][1])
    base_name = first["base"]
    if base_name != args.llm:
        run.log("the adapters were trained on %s; --llm %s is ignored for them"
                % (base_name, args.llm))
    scenarios = evaluate.scenarios_for(args.split, args.limit)
    store = runlog.Conversations(run)
    if not store.records and os.path.exists(run.path("conversations.json")):
        store.records = run.load_json("conversations.json")

    learner = student_mod.make(base_name, args,
                               lora_rank=(first.get("lora") or {}).get("r", 0))
    by_row, names = {}, {}
    if not args.no_untrained:
        base = learner.base_view()
        by_row["untrained"] = evaluate.play_row(run, store, scenarios, "untrained", args,
                                                base, args.who, model=base)
        names["untrained"] = "Untrained (%s)" % base_name
    for row, path in rows:
        learner.load(row, path, trainable=False)       # one small adapter per row
        by_row[row] = evaluate.play_row(run, store, scenarios, row, args,
                                        learner.base_view(), args.who,
                                        model=learner.view(row))
        names[row] = "Sotopia-RL %s (%s)" % (row, os.path.basename(train_dir))
    store.finalise()
    per_row, comparison = evaluate.write(run, by_row, names, args.split,
                                         baseline="bc" if "bc" in by_row else None)
    warnings = evaluate.warnings_for(per_row)
    if args.who == "all":
        warnings.append("the policy plays EVERY participant (decision R2): not comparable "
                        "with baselines that change only the chair")
    if learner.kind == "stub":
        warnings.append("scripted stand-in: these are not trained models")
    grpo_rows = [r for r in by_row if r.startswith("grpo_")]
    best = max(grpo_rows, key=lambda r: per_row[r]["metrics"]["total"]["pass_rate"]) \
        if grpo_rows else None
    results = {"step": config.STEP3, "train_run": train_dir, "split": args.split,
               "weights": train_res.get("weights"), "who": args.who,
               "student_temperature": args.student_temperature,
               "rows": {r: per_row[r] for r in by_row}, "comparison_vs_bc": comparison,
               "best_grpo_checkpoint_on_this_split": best,
               "used_in_step4": "grpo (the last epoch), decision R12",
               "n_scenarios": len(scenarios), "warnings": warnings}
    run.save_json("results.json", results)
    for w in warnings:
        run.log("WARNING: " + w)
    run.log("\n%s done -> %s" % (config.STEP3, run.dir))


if __name__ == "__main__":
    main()
