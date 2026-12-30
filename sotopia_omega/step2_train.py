"""STEP 2 of 4 - fine-tune the student on a corpus from step 1.

    python step2_train.py --corpus_run dsi --llm Qwen/Qwen3-8B --lora_r 16 --lora_alpha 32 --lora_dropout 0.05 --lr 1e-4 --epochs 3 --batch_size 32 --scheduler cosine --warmup_ratio 0.03 --cutoff_len 4096 --max_grad_norm 1.0 --weight_decay 0.0 --val_split random --val_size 0.1 --checkpoint best_loss --seed 1

--corpus_run   the name of a finished step-1 run (dsi, raw, nsi, ssi, ...), or 'latest'.
               One training run per corpus; the run is named after the corpus run unless
               --run_name is given.

Needs a GPU, PyTorch and peft. `--llm mock` runs the whole step with a scripted stand-in
that learns nothing (for the smoke test on a machine without PyTorch); `--llm tiny` trains
a small random model through the real code path.

Writes runs/step2_train/<run_name>/:
    student/                the adapter chosen by --checkpoint, + student.json
    checkpoints/epoch1 ...  one adapter per epoch; checkpoints/best (lowest held-out
                            loss) and checkpoints/final (last epoch) are copies
    train_log.json          per optimiser step: loss, gradient norm, learning rate, tokens
    eval_log.json           the held-out loss before training and after every epoch
    held_out_examples.json  which examples were held out (uid, turn)
    results.json            corpus and split counts, token lengths, examples cut by
                            --cutoff_len, the loss at the start and at the end, every
                            checkpoint's held-out loss, which one was chosen, warnings
    conversations.json      --probe_meetings valid meetings played with the student
                            before training (the adapter is still zero: the base model)
                            and with student/ after it - who it plays from the corpus,
                            decoded as in step 4; scored in results.json["probes"]
    loss.png  lr.png  grad_norm.png  token_lengths.png  probes.png
    config.json  log.txt
"""
import json
import os

import config
import corpus
import evaluate
import runlog
import student as student_mod
import training


def main():
    ap = config.parser(__doc__.split("\n\n")[0], ["model", "training"])
    g = ap.add_argument_group("step 2")
    g.add_argument("--corpus_run", default="latest",
                   help="a step-1 run name (or folder), or 'latest'")
    g.add_argument("--probe_meetings", type=int, default=10,
                   help="valid meetings played before and after training and saved to "
                        "conversations.json (0 = none)")
    args = config.parse(ap)
    source = runlog.find_run(config.HERE, config.STEP1, args.corpus_run)
    with open(os.path.join(source, "results.json"), encoding="utf-8") as f:
        made = json.load(f)
    with open(os.path.join(source, "config.json"), encoding="utf-8") as f:
        made_cfg = json.load(f)["config"]
    cfg = config.as_dict(args)
    cfg["corpus_source_run"] = source
    run = runlog.Run(config.HERE, config.STEP2,
                     args.run_name or os.path.basename(source), cfg)
    runlog.set_seed(args.seed)

    items = corpus.load(os.path.join(source, "corpus.jsonl"))
    if args.limit:
        items = items[:args.limit]
    corpus.check(items)
    if len(items) < 2:
        raise SystemExit("the corpus has %d example(s): nothing to train on" % len(items))
    split = corpus.split_random if args.val_split == "random" else corpus.split_by_scenario
    train_items, val_items = split(items, args.val_size, args.seed)
    run.log("corpus '%s' from %s: %d examples (%s); %d to train on, %d held out (%s)"
            % (made["corpus"], source, len(items), corpus.describe(items)["by_role"],
               len(train_items), len(val_items), args.val_split))
    run.save_json("held_out_examples.json",
                  [{"uid": e["uid"], "attempt": e["attempt"], "t": e["t"]}
                   for e in val_items])
    shared = len({e["uid"] for e in train_items} & {e["uid"] for e in val_items})

    learner = student_mod.fresh(args)
    learner.cutoff = args.cutoff_len
    lengths = learner.lengths(items)
    cut = sum(1 for _, was_cut in lengths if was_cut)
    meta = {"who": made["who"], "corpus": made["corpus"], "corpus_run": source,
            "corpus_actions": made_cfg.get("corpus_actions"),
            "expert_llm": made["expert_llm"], "examples": len(train_items)}
    store = runlog.Conversations(run)
    probe_scen = evaluate.scenarios_for("valid", args.probe_meetings) \
        if args.probe_meetings else []
    probes = {}

    def probe(row):
        recs = evaluate.play_row(run, store, probe_scen, "probe_" + row, args,
                                 learner.base_view(), made["who"], model=learner)
        probes[row] = evaluate.summarise(recs)
        t = probes[row]["metrics"]["total"]
        run.log("probe %s: pass rate %.3f, solved %.3f on %d valid meetings"
                % (row, t["pass_rate"], t["solved"], len(recs)))

    if probe_scen:
        probe("before_training")
    out = training.train(run, args, learner, train_items, val_items, meta)
    if probe_scen:
        learner.switch(run.path("student"))
        probe("after_training")
        runlog.plot_bars(run.path("probes.png"), "Probe meetings (%d valid), before and "
                         "after training" % len(probe_scen), "score", list(probes),
                         {c: [probes[k]["metrics"]["total"][c] or 0.0 for k in probes]
                          for c in ("pass_rate", "solved", "settled")})
    store.finalise()

    log, evals = out["log"], out["evals"]
    tenth = max(1, len(log) // 10)
    results = {
        "step": config.STEP2, "llm": args.llm, "student": learner.name,
        "trainable_parameters": learner.n_trainable(),
        "corpus": dict(corpus.describe(items), source_run=source, kind=made["corpus"],
                       who=made["who"], expert_llm=made["expert_llm"]),
        "split": {"kind": args.val_split, "train": len(train_items),
                  "held_out": len(val_items),
                  "scenarios_on_both_sides": shared},
        "tokens_per_example": {
            "mean": round(sum(n for n, _ in lengths) / len(lengths), 1),
            "max": max(n for n, _ in lengths),
            "cut_by_cutoff_len": cut, "cutoff_len": args.cutoff_len,
            "unit": "words" if learner.kind == "stub" else "tokens"},
        "optimiser_steps": out["total_steps"], "steps_per_epoch": out["steps_per_epoch"],
        "warmup_steps": out["warmup_steps"],
        "loss_first_steps": round(sum(r["loss"] for r in log[:tenth]) / tenth, 4),
        "loss_last_steps": round(sum(r["loss"] for r in log[-tenth:]) / tenth, 4),
        "held_out_loss": evals,
        "checkpoints": out["checkpoints"], "best_held_out_loss": out["best"],
        "final": out["final"], "chosen": out["chosen"],
        "student_folder": run.path("student"),
        "probes": {"n_meetings": len(probe_scen), "who": made["who"],
                   "student_temperature": args.student_temperature,
                   "rows": {k: {"metrics": v["metrics"]["total"],
                                "info": v["info_metrics"]["total"],
                                "behaviour": v["behaviour"]} for k, v in probes.items()},
                   "note": "a sanity check on a few valid meetings, not a result"},
    }
    warnings = []
    if learner.kind == "stub":
        warnings.append("--llm mock: nothing was trained; every number here is made up")
    if cut:
        warnings.append("%d of %d examples are longer than --cutoff_len %d and lost the "
                        "start of their prompt" % (cut, len(items), args.cutoff_len))
    if shared and args.val_split == "random":
        warnings.append("%d scenarios have examples on both sides of the split, so the "
                        "held-out loss is not a loss on unseen meetings (--val_split "
                        "scenario holds out whole scenarios)" % shared)
    losses = [e["val_loss"] for e in evals if e["val_loss"] is not None]
    if len(losses) >= 2 and losses[-1] > losses[0]:
        warnings.append("the held-out loss is higher after training than before (%.4f -> "
                        "%.4f)" % (losses[0], losses[-1]))
    if len(losses) >= 3 and out["best"] != out["final"]:
        warnings.append("the held-out loss was lowest at %s, not at the last epoch: later "
                        "epochs overfit" % out["best"])
    if out["total_steps"] < 100:
        warnings.append("only %d optimiser steps: the corpus is small for --batch_size %d"
                        % (out["total_steps"], args.batch_size))
    results["warnings"] = warnings

    steps = [r["step"] for r in log]
    series = {"training loss (moving average 10)": (
        steps, runlog.moving_average([r["loss"] for r in log], 10))}
    points = [e for e in evals if e["val_loss"] is not None]
    if points:
        series["held-out loss"] = ([e["step"] for e in points],
                                   [e["val_loss"] for e in points])
    runlog.plot_lines(run.path("loss.png"), "Fine-tuning on the '%s' corpus: negative "
                      "log-likelihood per target token" % made["corpus"],
                      "optimiser step", "loss", series)
    runlog.plot_lines(run.path("lr.png"), "Learning rate", "optimiser step", "lr",
                      {"lr": (steps, [r["lr"] for r in log])})
    runlog.plot_lines(run.path("grad_norm.png"), "Gradient norm before clipping "
                      "(moving average 10)", "optimiser step", "norm",
                      {"grad norm": (steps, runlog.moving_average(
                          [r["grad_norm"] for r in log], 10))})
    edges = [0, 512, 1024, 1536, 2048, 3072, 4096, 10 ** 9]
    labels = ["<512", "512-1023", "1024-1535", "1536-2047", "2048-3071", "3072-4095",
              ">=4096"]
    runlog.plot_bars(run.path("token_lengths.png"), "Length of the training examples "
                     "(prompt + target)", "examples", labels,
                     {"examples": [sum(lo <= n < hi for n, _ in lengths)
                                   for lo, hi in zip(edges, edges[1:])]})
    run.save_json("results.json", results)

    run.log("")
    run.log("loss %.4f -> %.4f over %d steps" % (results["loss_first_steps"],
                                                 results["loss_last_steps"],
                                                 out["total_steps"]))
    for c in out["checkpoints"]:
        run.log("  %s  held-out loss %s%s" % (
            c["name"], "-" if c["val_loss"] is None else "%.4f" % c["val_loss"],
            "   <- student/" if c["name"] == out["chosen"] else ""))
    for w in warnings:
        run.log("WARNING: " + w)
    run.log("\n%s done -> %s" % (config.STEP2, run.dir))


if __name__ == "__main__":
    main()
