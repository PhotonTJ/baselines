"""STEP 3 of 4 - train the strategist on the judged meetings.

    python step3_train.py --llm Qwen/Qwen3-8B --strategist Qwen/Qwen3-8B --tuning lora --lora_r 16 --lora_alpha 32 --lr 1e-5 1e-4 --epochs 3 --batch_size 32 --warmup_ratio 0.03 --scheduler cosine --cutoff_len 4096 --seed 1

The loss is the authors' reward-weighted likelihood, with the weights A_t of step 2:

    loss = mean over meetings of (1/T) * sum_t  A_t * NLL(strategy_t | meeting so far)

for --epochs passes over the fixed set, --batch_size meetings per optimiser step. A
positive weight makes a strategy more likely, a negative one less likely.

THE LEARNING RATE IS CHOSEN HERE, NOT GUESSED. The paper's 1e-6 is for full fine-tuning
and does not carry over to LoRA adapters. So --lr takes several values: the strategist is
trained once with each, from the same starting point, and each result plays the valid
scenarios (never trained on). A candidate whose strategies broke down (lost the format,
went empty, collapsed onto a few phrases) is rejected; of the rest, the one with the best
valid pass rate is kept as strategist/. Every candidate's checkpoint, training log and
valid meetings are saved. Give one value to skip the comparison.

The untrained strategist plays valid too ("before"), so the run says whether training
helped at all.

--tuning full is the authors' setting (one --lr, 1e-6) and needs far more memory.
In round 2 and later, training continues from the strategist that collected the data.

Writes runs/step3_train/<run_name>/:
    strategist/                the chosen strategist (LoRA adapters, or the full model)
    candidates/lr_<value>/     the strategist of each learning rate (when several)
    train_log.json             one row per optimiser step and learning rate: loss, NLL of
                               the strategies pushed up and of those pushed down, gradient
                               norm, lr
    valid_conversations.json   the valid meetings, turn by turn, before training and after
                               each learning rate
    results.json               every candidate's valid scores and what its strategies look
                               like, which was chosen and why, warnings
    loss.png, nll.png, lr.png, valid_before_after.png
"""
import json
import math
import os
import random
import shutil

import config
import data
import episode
import evaluate
import llm as llm_mod
import runlog
import strategist as strat_mod


def to_items(rl_data):
    """rl_data.json -> one item per meeting: the prompt, the target and the weight of
    each of its strategies."""
    items = []
    for row in rl_data:
        messages, examples = [], []
        for turn in row["conversations"]:
            if turn["from"] == "gpt":
                examples.append((list(messages), turn["value"], float(turn["score"])))
                messages.append({"role": "assistant", "content": turn["value"]})
            else:
                messages.append({"role": "system" if turn["from"] == "system" else "user",
                                 "content": turn["value"]})
        if examples:
            items.append({"key": row["key"], "T": len(examples), "examples": examples})
    return items


def phase(records):
    if not records:
        return None
    return {"metrics": evaluate.summarise(records)["total"],
            "strategies": episode.strategy_stats(records)}


def broken(after, before):
    """Reasons a trained strategist is not usable, from its valid strategies."""
    s, reasons = after["strategies"], []
    if s.get("followed_format", 1) < 0.9:
        reasons.append("only %.0f%% of its strategies follow the 'Strategy: ...' format"
                       % (100 * s["followed_format"]))
    if s.get("empty", 0) > 0.1:
        reasons.append("%.0f%% of its strategies are empty" % (100 * s["empty"]))
    if before and s.get("unique", 1) < before["strategies"].get("unique", 1) - 0.2:
        reasons.append("its strategies collapsed onto a few phrases (unique %.0f%% -> "
                       "%.0f%%)" % (100 * before["strategies"]["unique"], 100 * s["unique"]))
    return reasons


def main():
    ap = config.parser(__doc__.split("\n\n")[0])
    g = ap.add_argument_group("step 3")
    g.add_argument("--rewards_run", default="latest", help="a step-2 run name, or 'latest'")
    g.add_argument("--lr", type=float, nargs="+", default=None,
                   help="one or more learning rates; with several, the best on valid is "
                        "kept. default: 1e-5 1e-4 with --tuning lora (chosen: they "
                        "bracket the usual range for adapters), 1e-6 with --tuning full "
                        "(paper)")
    g.add_argument("--epochs", type=int, default=3, help="paper: 3")
    g.add_argument("--batch_size", type=int, default=32,
                   help="meetings per optimiser step. paper: 32")
    g.add_argument("--warmup_ratio", type=float, default=0.03, help="paper: 3%%")
    g.add_argument("--scheduler", default="cosine", choices=["cosine", "constant"],
                   help="paper: cosine")
    g.add_argument("--cutoff_len", type=int, default=4096, help="authors' config: 4096")
    g.add_argument("--max_grad_norm", type=float, default=1.0)
    g.add_argument("--weight_decay", type=float, default=0.0)
    g.add_argument("--negative_nll_cap", type=float, default=8.0,
                   help="a strategy with a negative weight is no longer pushed down once "
                        "its NLL per token is above this (it is then already very "
                        "unlikely); keeps the loss from running away")
    g.add_argument("--grad_checkpointing", action="store_true",
                   help="trade speed for memory if training runs out of GPU memory")
    g.add_argument("--valid_meetings", type=int, default=45,
                   help="valid scenarios played before and after training (0 = skip; "
                        "needs a single --lr)")
    g.add_argument("--from_base", action="store_true",
                   help="round > 1: start from the base model instead of continuing from "
                        "the strategist that collected the data")
    args = ap.parse_args()
    if args.lr is None:
        args.lr = [1e-5, 1e-4] if args.tuning == "lora" else [1e-6]
    args.lr = sorted(set(args.lr))
    if len(args.lr) > 1 and args.tuning == "full":
        raise SystemExit("comparing learning rates keeps a copy of the trainable weights "
                         "in memory, which is only practical with --tuning lora. Give "
                         "one --lr with --tuning full.")
    if len(args.lr) > 1 and not args.valid_meetings:
        raise SystemExit("several learning rates are compared on the valid meetings: "
                         "give one --lr, or leave --valid_meetings above 0")

    cfg = config.as_dict(args)
    rewards_dir = runlog.find_run(config.HERE, config.STEP2, args.rewards_run)
    with open(os.path.join(rewards_dir, "results.json"), encoding="utf-8") as f:
        judged = json.load(f)
    with open(os.path.join(judged["collect_dir"], "results.json"), encoding="utf-8") as f:
        collected = json.load(f)
    round_no = collected.get("round", 1)
    init = None if args.from_base else collected.get("strategist_checkpoint")
    cfg.update(rewards_dir=rewards_dir, round=round_no, init_checkpoint=init)
    run = runlog.Run(config.HERE, config.STEP3, args.run_name, cfg)

    with open(os.path.join(rewards_dir, "rl_data.json"), encoding="utf-8") as f:
        items = to_items(json.load(f))
    if args.limit:
        items = items[:args.limit]
    all_weights = [w for it in items for _, _, w in it["examples"]]
    n_pos, n_neg = sum(w > 0 for w in all_weights), sum(w < 0 for w in all_weights)
    steps_per_epoch = math.ceil(len(items) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    warmup = int(args.warmup_ratio * total_steps)
    run.log("step 3 (round %s): %d meetings, %d strategies pushed up and %d pushed down, "
            "%d optimiser steps (%d epochs x %d), warm-up %d, tuning %s, lr %s"
            % (round_no, len(items), n_pos, n_neg, total_steps, args.epochs,
               steps_per_epoch, warmup, args.tuning, args.lr))
    if not n_pos + n_neg:
        raise SystemExit("no strategy has a non-zero weight: nothing to train on. Look at "
                         "%s/results.json." % rewards_dir)

    valid = data.load("valid")[:args.valid_meetings] if args.valid_meetings else []
    llm = llm_mod.make_llm(args.llm, args.llm_dtype, args.llm_device_map,
                           weights=True) if valid else None     # the strategist trains on them
    strategist = strat_mod.trainable(args.strategist, args, llm, init)
    run.log("strategist: %s, %d trainable parameters"
            % (strategist.label, strategist.n_trainable()))

    store = runlog.Conversations(run, "valid_conversations")
    # an interrupted run retrains from the start, so only the "before" meetings stay valid
    store.keep(lambda r: r.get("phase") == "before")
    before_records = evaluate.play(run, store, valid, llm, strategist, args, "before") \
        if valid else []
    before = phase(before_records)
    start = strategist.snapshot() if len(args.lr) > 1 else None

    # ---------------------------------------------------------------- training
    log, candidates = [], []
    for lr in args.lr:
        if candidates:
            strategist.restore(start)           # every learning rate starts from the same
        name = "lr_%g" % lr
        run.log("\n----- learning rate %g -----" % lr)
        strategist.start_training(lr, total_steps, warmup, args.weight_decay,
                                  args.max_grad_norm, args.cutoff_len, args.scheduler,
                                  args.grad_checkpointing, args.negative_nll_cap)
        rows, step, failed = [], 0, None
        for epoch in range(1, args.epochs + 1):
            order = list(items)
            random.Random(args.seed * 1000 + epoch).shuffle(order)
            for i in range(0, len(order), args.batch_size):
                step += 1
                stats = strategist.train_step(order[i:i + args.batch_size])
                stats.update(step=step, epoch=epoch, lr_setting=lr)
                rows.append(stats)

                def show(key):
                    return "-" if stats.get(key) is None else "%.4f" % stats[key]
                run.log("[lr %g] step %d/%d  epoch %d  loss %.5f  nll up %s  nll down %s  "
                        "grad %s  lr %.3g  (%d strategies)"
                        % (lr, step, total_steps, epoch, stats["loss"],
                           show("nll_positive_weight"), show("nll_negative_weight"),
                           show("grad_norm"), stats["lr"], stats["examples"]))
                if stats["nll"] is not None and not math.isfinite(stats["nll"]):
                    failed = "the loss stopped being finite at step %d" % step
                    break
            if failed:
                break
        log += rows
        run.save_json("train_log.json", log)
        up = [r["nll_positive_weight"] for r in rows if r["nll_positive_weight"] is not None]
        down = [r["nll_negative_weight"] for r in rows if r["nll_negative_weight"] is not None]
        tenth = max(1, len(up) // 10)
        cand = {"lr": lr, "optimiser_steps": step, "rejected": [failed] if failed else [],
                "nll_pushed_up_first_steps": round(sum(up[:tenth]) / tenth, 4) if up else None,
                "nll_pushed_up_last_steps": round(sum(up[-tenth:]) / tenth, 4) if up else None,
                "nll_pushed_down_last_steps": round(
                    sum(down[-max(1, len(down) // 10):]) / max(1, len(down) // 10), 4)
                if down else None,
                "valid": None, "checkpoint": None}
        if not failed:
            path = run.path("strategist") if len(args.lr) == 1 else \
                run.path(os.path.join("candidates", name))
            strategist.save(path, {"round": round_no, "rewards_dir": rewards_dir, "lr": lr,
                                   "optimiser_steps": step, "init_checkpoint": init})
            cand["checkpoint"] = path
            run.log("saved the strategist to %s" % path)
            if valid:
                cand["valid"] = phase(evaluate.play(run, store, valid, llm, strategist,
                                                    args, "after_" + name))
                cand["rejected"] = broken(cand["valid"], before)
        candidates.append(cand)

    # ---------------------------------------------------------------- choosing
    usable = [c for c in candidates if c["checkpoint"] and not c["rejected"]]
    saved = [c for c in candidates if c["checkpoint"]]
    warnings = []
    if not saved:
        run.save_json("results.json", {"candidates": candidates, "warnings": [
            "every learning rate failed; no strategist was saved"]})
        raise SystemExit("every learning rate failed (see results.json). Try smaller ones.")
    if usable:
        chosen = max(usable, key=lambda c: (c["valid"]["metrics"]["pass_rate"]
                                            if c["valid"] else 0.0, -c["lr"]))
    else:
        chosen = min(saved, key=lambda c: c["lr"])
        warnings.append("EVERY learning rate produced a strategist whose strategies broke "
                        "down; the smallest one was kept, but do not report it as EPO "
                        "without looking at valid_conversations.json. Reasons: %s"
                        % {c["lr"]: c["rejected"] for c in candidates})
    if len(args.lr) > 1:
        shutil.rmtree(run.path("strategist"), ignore_errors=True)
        shutil.copytree(chosen["checkpoint"], run.path("strategist"))
        run.log("\nchosen learning rate: %g -> %s" % (chosen["lr"], run.path("strategist")))

    after = chosen["valid"]
    results = {
        "round": round_no, "rewards_dir": rewards_dir, "init_checkpoint": init,
        "strategist": strategist.label, "tuning": args.tuning,
        "trainable_parameters": strategist.n_trainable(),
        "n_meetings": len(items), "strategies_pushed_up": n_pos,
        "strategies_pushed_down": n_neg,
        "optimiser_steps_per_learning_rate": total_steps,
        "learning_rates_tried": args.lr, "chosen_lr": chosen["lr"],
        "candidates": candidates,
        "prompts_cut_to_cutoff_len": strategist.truncated,
        "valid_before": before, "valid_after": after,
        "model_output_problems": evaluate.problems(store.records),
    }
    if len(args.lr) > 1:
        warnings.append("the learning rate was chosen on %d valid meetings, one sampled "
                        "run each: a difference of a few points of pass rate between "
                        "candidates is noise" % len(valid))
    for c in candidates:
        if c["rejected"] and c is not chosen:
            warnings.append("lr %g rejected: %s" % (c["lr"], "; ".join(c["rejected"])))
    if strategist.truncated:
        warnings.append("%d training prompts were longer than --cutoff_len and lost their "
                        "oldest part" % strategist.truncated)
    if before and after and after["metrics"]["pass_rate"] < before["metrics"]["pass_rate"]:
        warnings.append("on valid the trained strategist scores LOWER than before "
                        "training (pass rate %.3f -> %.3f, %d meetings each, one sampled "
                        "run: a small gap is noise). Report the '--policy base' row of "
                        "step 4 next to '--policy rl'."
                        % (before["metrics"]["pass_rate"], after["metrics"]["pass_rate"],
                           len(valid)))
    results["warnings"] = warnings

    # ---------------------------------------------------------------- files
    store.finalise()
    by_lr = {lr: [r for r in log if r["lr_setting"] == lr] for lr in args.lr}
    runlog.plot_lines(run.path("loss.png"), "EPO: reward-weighted loss (moving average 10)",
                      "optimiser step", "loss",
                      {"lr %g" % lr: ([r["step"] for r in rows], runlog.moving_average(
                          [r["loss"] for r in rows], 10)) for lr, rows in by_lr.items()})
    nll_series = {}
    for lr, rows in by_lr.items():
        for key, label in (("nll_positive_weight", "pushed up"),
                           ("nll_negative_weight", "pushed down")):
            got = [(r["step"], r[key]) for r in rows if r.get(key) is not None]
            if got:
                nll_series["lr %g, %s" % (lr, label)] = (
                    [s for s, _ in got], runlog.moving_average([v for _, v in got], 10))
    runlog.plot_lines(run.path("nll.png"),
                      "EPO: NLL per token of the strategies (moving average 10)",
                      "optimiser step", "NLL per token", nll_series)
    runlog.plot_lines(run.path("lr.png"), "EPO: learning rate", "optimiser step", "lr",
                      {"lr %g" % lr: ([r["step"] for r in rows], [r["lr"] for r in rows])
                       for lr, rows in by_lr.items()})
    if before:
        cols = ["pass_rate", "solved", "content", "prov"]
        groups = {"before": [before["metrics"][c] for c in cols]}
        for c in candidates:
            if c["valid"]:
                groups["lr %g%s" % (c["lr"], " (chosen)" if c is chosen and
                                    len(candidates) > 1 else "")] = \
                    [c["valid"]["metrics"][col] for col in cols]
        runlog.plot_bars(run.path("valid_before_after.png"),
                         "EPO on valid (%d meetings): before and after training"
                         % len(valid), "score", cols, groups)
    run.save_json("results.json", results)

    run.log("")

    def line(name, ph):
        m, s = ph["metrics"], ph["strategies"]
        run.log("%-22s pass %.3f  solved %.3f  content %.3f  prov %.3f  | strategies: "
                "unique %.2f, mean words %.1f, format %.2f"
                % (name, m["pass_rate"], m["solved"], m["content"], m["prov"],
                   s.get("unique", 0), s.get("mean_words", 0), s.get("followed_format", 0)))
    if before:
        line("valid, before", before)
    for c in candidates:
        run.log("lr %g: NLL of strategies pushed up %s -> %s, pushed down ends at %s%s"
                % (c["lr"], c["nll_pushed_up_first_steps"], c["nll_pushed_up_last_steps"],
                   c["nll_pushed_down_last_steps"],
                   "   REJECTED: " + "; ".join(c["rejected"]) if c["rejected"] else ""))
        if c["valid"]:
            line("valid, lr %g%s" % (c["lr"], " *" if c is chosen else ""), c["valid"])
    for w in warnings:
        run.log("WARNING: " + w)
    run.log("\nstep 3 done -> %s" % run.dir)


if __name__ == "__main__":
    main()
