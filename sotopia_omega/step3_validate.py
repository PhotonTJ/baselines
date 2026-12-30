"""STEP 3 of 4 - every checkpoint of a training run on the 45 valid scenarios, next to the
untrained model. Plain prompts only: no rating, no strategy, no hidden call.

    python step3_validate.py --train_run dsi --checkpoints all --split valid --student_temperature 0 --temperature 0.8 --top_p 0.95 --top_k 20 --advisor_max_tokens 160 --chair_max_tokens 96 --settle_max_tokens 768 --sdiv auto --sdiv_alpha 10 --seed 1

--train_run     the name of a finished step-2 run, or 'latest'
--checkpoints   all (default): every epoch's adapter. chosen: only student/.

What this step is for: seeing whether the student still writes usable turns (readable
settlements, JSON replies), whether the held-out loss and the valid score agree on which
epoch is best, and how far the student is from the untrained model before the test set is
touched. It does NOT change which checkpoint step 4 uses - that is step 2's --checkpoint.
With 45 meetings a difference of a few points of pass rate between epochs is noise.

Who the student plays is read from the checkpoint (how it was trained): every participant,
or the chair only.

Writes runs/step3_validate/<run_name>/:
    results.json            per row: Pass Rate, Solved, Content, Prov., Turns; the
                            information metrics; S_div; format problems; and each
                            checkpoint against the untrained model, scenario by scenario
    conversations.json      every meeting of every row, turn by turn
    turns.json              every spoken turn next to its meeting's score, for quoting
    valid_table.txt  paper_table.txt  info_metrics.json
    valid_by_epoch.png  rows.png  info_metrics.png  coverage_by_turn.png
    by_domain_<row>.png  by_participants_<row>.png
    config.json  log.txt
"""
import json
import os

import config
import evaluate
import runlog
import sdiv
import student as student_mod


def main():
    ap = config.parser(__doc__.split("\n\n")[0], ["model", "meeting", "student"])
    g = ap.add_argument_group("step 3")
    g.add_argument("--train_run", default="latest",
                   help="a step-2 run name (or folder), or 'latest'")
    g.add_argument("--checkpoints", default="all", choices=["all", "chosen"])
    g.add_argument("--split", default="valid", choices=config.SPLITS)
    args = config.parse(ap)
    source = runlog.find_run(config.HERE, config.STEP2, args.train_run)
    with open(os.path.join(source, "results.json"), encoding="utf-8") as f:
        made = json.load(f)
    cfg = config.as_dict(args)
    cfg["train_source_run"] = source
    run = runlog.Run(config.HERE, config.STEP3,
                     args.run_name or os.path.basename(source), cfg)

    if args.checkpoints == "all":
        ckpts = [(c["name"], c["path"]) for c in made["checkpoints"]]
        if not all(os.path.isdir(p) for _, p in ckpts):   # the run folder was moved
            ckpts = [(n, os.path.join(source, "checkpoints", n)) for n, _ in ckpts]
    else:
        ckpts = [(made["chosen"], os.path.join(source, "student"))]
    meta = student_mod.read_meta(ckpts[0][1])
    who = meta["who"]
    scenarios = evaluate.scenarios_for(args.split, args.limit)
    run.log("%s: %d scenarios; student trained on corpus '%s' (%s), plays %s; "
            "checkpoints: %s"
            % (args.split, len(scenarios), meta["corpus"], meta.get("expert_llm"),
               "every participant" if who == "all" else "the chair only",
               ", ".join(n for n, _ in ckpts)))
    embed = sdiv.embedder(args.sdiv, run.log)

    learner = student_mod.load(ckpts[0][1], args)
    base = learner.base_view()
    store = runlog.Conversations(run)
    if not store.records and os.path.exists(run.path("conversations.json")):
        store.records = run.load_json("conversations.json")
    by_row = {"untrained": evaluate.play_row(run, store, scenarios, "untrained", args,
                                             base, who, model=base, embed=embed)}
    for i, (name, path) in enumerate(ckpts):
        if i:
            learner.switch(path)
        by_row[name] = evaluate.play_row(run, store, scenarios, name, args, base, who,
                                         model=learner, embed=embed)
    store.finalise()

    names = {r: r for r in by_row}
    names["untrained"] = "Untrained (%s)" % meta["base"]
    for name, _ in ckpts:
        names[name] = "SOTOPIA-Omega student, %s corpus, %s" % (meta["corpus"], name)
    per_row, comparison = evaluate.write(run, by_row, names, args.split, "untrained")

    val_loss = {c["name"]: c["val_loss"] for c in made["checkpoints"]}
    rows = [n for n, _ in ckpts]
    best_valid = max(rows, key=lambda r: (per_row[r]["metrics"]["total"]["pass_rate"] or 0))
    results = {
        "step": config.STEP3, "split": args.split, "train_run": source,
        "student": meta, "who": who, "n_scenarios": len(scenarios),
        "student_temperature": args.student_temperature,
        "rows": per_row,
        "held_out_loss": val_loss,
        "chosen_by_step2": made["chosen"], "best_held_out_loss": made["best_held_out_loss"],
        "final": made["final"], "best_pass_rate_on_valid": best_valid,
        "paired_comparison": {"baseline": "untrained", "rows": comparison},
    }
    warnings = evaluate.warnings_for(per_row)
    def valid_pass(r):
        return per_row[r]["metrics"]["total"]["pass_rate"] or 0

    if made["chosen"] in per_row and valid_pass(best_valid) > valid_pass(made["chosen"]):
        warnings.append("on valid the highest pass rate is at %s, but step 2 chose %s "
                        "(its --checkpoint rule). With %d meetings this difference may "
                        "be noise; it is reported, not acted on."
                        % (best_valid, made["chosen"], len(scenarios)))
    chosen_row = per_row.get(made["chosen"])
    if chosen_row and (chosen_row["metrics"]["total"]["pass_rate"] or 0) < \
            (per_row["untrained"]["metrics"]["total"]["pass_rate"] or 0):
        warnings.append("the chosen checkpoint scores LOWER than the untrained model on "
                        "valid (%.3f vs %.3f)"
                        % (chosen_row["metrics"]["total"]["pass_rate"],
                           per_row["untrained"]["metrics"]["total"]["pass_rate"]))
    if learner.kind == "stub":
        warnings.append("scripted stand-in: every row is the same scripted model")
    results["warnings"] = warnings

    order = ["untrained"] + rows
    cols = ("pass_rate", "solved", "content", "prov")
    runlog.plot_bars(run.path("valid_by_epoch.png"),
                     "Valid (%d meetings): untrained and every checkpoint" % len(scenarios),
                     "score", order,
                     {c: [per_row[r]["metrics"]["total"][c] for r in order] for c in cols})
    lines = ["%-12s%10s%10s%10s%10s%10s%12s%12s%10s" % (
        "row", "pass", "solved", "content", "prov", "settled", "needed out", "held-out",
        "S_div")]
    for r in order:
        t = per_row[r]["metrics"]["total"]
        lines.append("%-12s%10.3f%10.3f%10.3f%10.3f%10.3f%12.3f%12s%10s%s" % (
            r, t["pass_rate"], t["solved"], t["content"] or 0, t["prov"] or 0,
            t["settled"], t["required_revealed"] or 0,
            "-" if val_loss.get(r) is None else "%.4f" % val_loss[r],
            "-" if per_row[r]["s_div"]["meeting"] is None
            else "%.3f" % per_row[r]["s_div"]["meeting"],
            "   <- step 2's choice" if r == made["chosen"] else ""))
    with open(run.path("valid_table.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    run.save_json("results.json", results)
    run.log("\n" + "\n".join(lines))
    for w in warnings:
        run.log("WARNING: " + w)
    run.log("\n%s done -> %s" % (config.STEP3, run.dir))


if __name__ == "__main__":
    main()
