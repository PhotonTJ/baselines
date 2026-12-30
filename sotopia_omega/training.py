"""The fine-tuning loop of step 2.

One learning rate, a cosine schedule with a warm-up given as a SHARE of the steps (the
released script sets both --warmup_steps 60 and --warmup_ratio 0.03; 60 steps would be a
large part of a small corpus, so the ratio is what is used here).

The held-out loss is measured before the first update, at the end of every epoch, and
every --eval_steps optimiser steps if that is set. An adapter is saved at the end of every
epoch (checkpoints/epoch1, ...). Two of them get a second name:

    checkpoints/best    lowest held-out loss   (the released script: load_best_model_at_end)
    checkpoints/final   the last epoch         (the paper's text: "the final checkpoint")

and `student/` is a copy of the one --checkpoint asks for (best_loss: chosen, decision O11).
"""
import math
import os
import random
import shutil


def add_args(g):
    g.add_argument("--lora_r", type=int, default=16,
                   help="chosen (O10): this project's adapter size. paper: 8")
    g.add_argument("--lora_alpha", type=int, default=32, help="chosen (O10). paper: 16")
    g.add_argument("--lora_dropout", type=float, default=0.05,
                   help="chosen (O10). The released script sets none (0)")
    g.add_argument("--lr", type=float, default=1e-4,
                   help="chosen (O10): this project's rate for adapters. paper: 5e-5 (1e-5 for "
                        "Llama3)")
    g.add_argument("--epochs", type=int, default=3, help="paper: 3")
    g.add_argument("--batch_size", type=int, default=32,
                   help="examples per optimiser step. paper: 32. Each example is its own "
                        "forward pass, so this does not change memory use.")
    g.add_argument("--scheduler", default="cosine", choices=["cosine", "constant"],
                   help="paper: cosine")
    g.add_argument("--warmup_ratio", type=float, default=0.03,
                   help="released script: 0.03 (and also --warmup_steps 60, not used here)")
    g.add_argument("--cutoff_len", type=int, default=4096,
                   help="paper: 4096 tokens per sequence. A longer prompt loses its "
                        "start; how many did is in results.json.")
    g.add_argument("--max_grad_norm", type=float, default=1.0)
    g.add_argument("--weight_decay", type=float, default=0.0)
    g.add_argument("--grad_checkpointing", action="store_true",
                   help="trade speed for memory if training runs out of GPU memory")
    g.add_argument("--val_split", default="random", choices=["random", "scenario"],
                   help="random (chosen, O11; released script): a random share of the "
                        "EXAMPLES is held out, so turns of one meeting can be on both "
                        "sides. scenario: whole scenarios are held out.")
    g.add_argument("--val_size", type=float, default=0.1, help="paper: 0.1")
    g.add_argument("--val_examples", type=int, default=0,
                   help="measure the held-out loss on at most this many examples "
                        "(0 = all of them)")
    g.add_argument("--eval_steps", type=int, default=0,
                   help="also measure the held-out loss every N optimiser steps (0 = at "
                        "the end of each epoch only). released script: 200")
    g.add_argument("--checkpoint", default="best_loss", choices=["best_loss", "final"],
                   help="which adapter becomes student/. best_loss (chosen, O11; released "
                        "script). final: the last epoch (the paper's text).")


def train(run, args, student, train_items, val_items, meta):
    """-> {"log": per-step rows, "evals": held-out loss rows, "checkpoints": [...],
    "best": name, "final": name, "chosen": name}"""
    steps_per_epoch = math.ceil(len(train_items) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    warmup = int(round(args.warmup_ratio * total_steps))
    held = val_items[:args.val_examples] if args.val_examples else val_items
    run.log("%d training examples, %d held out (%d used for the loss); %d optimiser steps "
            "(%d epochs x %d), warm-up %d, lr %g, LoRA r%d alpha %d dropout %g"
            % (len(train_items), len(val_items), len(held), total_steps, args.epochs,
               steps_per_epoch, warmup, args.lr, args.lora_r, args.lora_alpha,
               args.lora_dropout))
    run.log("student: %s, %d trainable parameters" % (student.name, student.n_trainable()))

    student.start_training(args.lr, total_steps, warmup, args.weight_decay,
                           args.max_grad_norm, args.cutoff_len, args.scheduler,
                           args.grad_checkpointing)
    log, evals, saved = [], [], []

    def held_out(step, epoch, when):
        loss = student.eval_loss(held) if held else None
        evals.append({"step": step, "epoch": epoch, "when": when, "val_loss": loss})
        run.log("held-out loss %s: %s" % (when, "-" if loss is None else "%.4f" % loss))
        run.save_json("eval_log.json", evals)
        return loss

    held_out(0, 0, "before training")
    step = 0
    for epoch in range(1, args.epochs + 1):
        order = list(train_items)
        random.Random(args.seed * 1000 + epoch).shuffle(order)
        for i in range(0, len(order), args.batch_size):
            step += 1
            stats = student.sft_step(order[i:i + args.batch_size])
            stats.update(step=step, epoch=epoch)
            log.append(stats)
            run.log("step %d/%d  epoch %d  loss %.4f  grad %.3f  lr %.3g  (%d examples, "
                    "%d target tokens)" % (step, total_steps, epoch, stats["loss"],
                                           stats["grad_norm"], stats["lr"],
                                           stats["examples"], stats["tokens"]))
            if not math.isfinite(stats["loss"]):
                run.save_json("train_log.json", log)
                raise SystemExit("the loss stopped being finite at step %d (see "
                                 "train_log.json). Try a smaller --lr." % step)
            if args.eval_steps and step % args.eval_steps == 0 \
                    and i + args.batch_size < len(order):
                held_out(step, epoch, "step %d" % step)
        run.save_json("train_log.json", log)
        loss = held_out(step, epoch, "end of epoch %d" % epoch)
        name = "epoch%d" % epoch
        path = run.path(os.path.join("checkpoints", name))
        student.save(path, dict(meta, epoch=epoch, optimiser_steps=step, val_loss=loss,
                                lr=args.lr))
        saved.append({"name": name, "path": path, "epoch": epoch, "step": step,
                      "val_loss": loss})
        run.log("saved %s" % path)

    final = saved[-1]
    scored = [c for c in saved if c["val_loss"] is not None]
    best = min(scored, key=lambda c: (c["val_loss"], c["epoch"])) if scored else final
    chosen = best if args.checkpoint == "best_loss" else final
    for alias, ckpt in (("best", best), ("final", final)):
        _copy(ckpt["path"], run.path(os.path.join("checkpoints", alias)))
    _copy(chosen["path"], run.path("student"))
    run.log("best held-out loss: %s; final: %s; student/ = %s (--checkpoint %s)"
            % (best["name"], final["name"], chosen["name"], args.checkpoint))
    return {"log": log, "evals": evals, "checkpoints": saved, "best": best["name"],
            "final": final["name"], "chosen": chosen["name"], "total_steps": total_steps,
            "steps_per_epoch": steps_per_epoch, "warmup_steps": warmup}


def _copy(src, dst):
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst)
