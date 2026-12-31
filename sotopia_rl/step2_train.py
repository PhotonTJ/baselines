"""STEP 2 of 4 - behaviour cloning, the reward model, GRPO.

    python step2_train.py --run_name sotopia_rl --collect_run episodes --stages bc,rm,grpo --weights 1,1,1 --bc_lr 1e-4 --bc_batch_size 2 --bc_epochs 3 --rm_lr 4e-5 --rm_batch_size 1 --rm_steps 8000 --grpo_lr 5e-6 --grpo_batch_states 4 --num_generations 16 --grpo_epochs 2 --beta 0.04 --grpo_temperature 1.0 --lora_r 8 --lora_alpha 16 --lora_dropout 0.05 --cutoff_len 4096 --probe_meetings 10 --seed 1

The paper's Goal-RL row (the reward model trained on the goal dimension only, GRPO from
the SAME behaviour-cloned policy):

    python step2_train.py --run_name goal_rl --collect_run episodes --stages rm,grpo --bc_from sotopia_rl --weights 1,0,0 --seed 1

STAGES (--stages, in this order)
  bc    the policy adapter cloned on EVERY action of the episodes, the settlement included
        (decisions R1, R9): 3 epochs, the epoch with the lowest held-out loss -> bc/
  rm    the reward model (R10): an adapter + a scalar head on the same base, regressing
        the combined label (labels.py, --weights) of every labelled action; held-out MSE
        and within-meeting pair-ranking every --rm_eval_steps; the best pair-ranking -> rm/
  grpo  (R11) from bc/: for each labelled state, --num_generations candidates from the
        policy, each turned into an action by the meeting's own rule and scored by the
        reward model; the policy is updated against a frozen copy of bc/ (KL, --beta).
        A checkpoint after each epoch; the last -> grpo/  (the paper: the final one)
  --bc_from RUN  use RUN's bc/ instead of training one (Goal-RL above)
  --rm_from RUN  use RUN's rm/ instead of training one. GRPO alone, from a run whose bc and
                 rm stages are done (it may have been stopped during GRPO):
                     python step2_train.py --run_name grpo_only --stages grpo \
                         --bc_from RUN --rm_from RUN --collect_run RUN'S_STEP1_RUN

CONVERSATIONS. --probe_meetings valid meetings (the first N of the valid split) are played
with the model the run starts from (untrained, or bc_from's policy), after BC, and after
each GRPO epoch; who the policy speaks for and how it is decoded as in step 4 (--who,
--student_temperature). They are in conversations.json, scored in results.json["probes"].

Writes runs/step2_train/<run_name>/:
    bc/  rm/  grpo/            the adapters (rm/ holds the scalar head too)
    checkpoints/               bc_epochN, grpo_epochN
    results.json               every stage's numbers, the probes, warnings
    conversations.json         the probe meetings
    bc_train_log.json  bc_eval_log.json  rm_train_log.json  rm_eval_log.json
    rm_predictions.json        held-out actions: label, prediction, the action
    grpo_log.json              per step: reward mean/spread, skipped groups, KL, loss
    grpo_samples.jsonl         every candidate, its action and score
    bc_loss.png  rm_loss.png  rm_eval.png  grpo_reward.png  grpo_kl.png  probes.png
    config.json  log.txt
"""
import json
import math
import os
import random
import shutil
import statistics

import config
import evaluate
import labels
import meeting
import runlog
import student as student_mod
import verifier


def main():
    ap = config.parser(__doc__.split("\n\n")[0],
                       ["model", "meeting", "training", "student"])
    g = ap.add_argument_group("step 2")
    g.add_argument("--collect_run", default="latest", help="a step-1 run, or 'latest'")
    g.add_argument("--stages", default="bc,rm,grpo")
    g.add_argument("--bc_from", default="",
                   help="a step-2 run (or folder) whose bc/ is the policy to start from; "
                        "skips the bc stage")
    g.add_argument("--rm_from", default="",
                   help="a step-2 run (or folder) whose rm/ is the reward model GRPO "
                        "follows; skips the rm stage")
    args = config.parse(ap)
    stages = [x.strip() for x in args.stages.split(",") if x.strip()]
    if any(x not in ("bc", "rm", "grpo") for x in stages):
        raise SystemExit("--stages: bc, rm, grpo")
    if "bc" in stages and args.bc_from:
        raise SystemExit("--bc_from replaces the bc stage: drop bc from --stages")
    if "rm" in stages and args.rm_from:
        raise SystemExit("--rm_from replaces the rm stage: drop rm from --stages")
    if "grpo" in stages and "rm" not in stages and not args.rm_from:
        raise SystemExit("grpo needs a reward model: add rm, or --rm_from")
    if "grpo" in stages and "bc" not in stages and not args.bc_from:
        raise SystemExit("grpo starts from a behaviour-cloned policy: add bc, or --bc_from")
    weights = labels.parse_weights(args.weights)

    source = runlog.find_run(config.HERE, config.STEP1, args.collect_run)
    cfg = config.as_dict(args)
    cfg["collect_run_dir"] = source
    bc_dir = None
    if args.bc_from:
        bc_dir = cfg["bc_from_dir"] = stage_of(args.bc_from, "bc")
    rm_dir = None
    if args.rm_from:
        rm_dir = cfg["rm_from_dir"] = stage_of(args.rm_from, "rm")
        rm_meta = student_mod.read_meta(rm_dir)
        if rm_meta.get("weights") != weights:
            raise SystemExit("%s was trained with the label weights %s; this run has %s "
                             "(--weights)" % (rm_dir, rm_meta.get("weights"), weights))
    run = runlog.Run(config.HERE, config.STEP2, args.run_name, cfg, resume_ok=False)
    runlog.set_seed(args.seed)
    step1 = json.load(open(os.path.join(source, "config.json"), encoding="utf-8"))["config"]
    rows = labels.load(os.path.join(source, "labels.jsonl"))
    scen = {s["uid"]: s for s in evaluate.scenarios_for(step1["split"])}
    norm = labels.fit(rows, weights)
    for e in rows:
        e["label"] = labels.combine(e["r"], norm) if e["r"] else None
    train_rows, held_rows = labels.split_by_scenario(rows, args.val_size, args.seed)
    run.log("episodes from %s: %d actions (%d labelled), %d scenarios held out; weights %s"
            % (source, len(rows), sum(e["label"] is not None for e in rows),
               len({e["uid"] for e in held_rows}), weights))
    run.log("label normaliser (min, max per dimension): %s" % norm["min_max"])
    if step1.get("episode_llm") and step1["episode_llm"] != args.llm:
        run.log("episodes were played by %s; the policy is %s" % (step1["episode_llm"], args.llm))

    learner = student_mod.make(args.llm, args)
    lora = {"r": args.lora_r, "alpha": args.lora_alpha, "dropout": args.lora_dropout}
    meta = {"who": args.who, "weights": weights, "collect_run": source,
            "episode_llm": step1.get("episode_llm") or step1.get("llm")}
    results = {"step": config.STEP2, "stages": stages, "llm": args.llm, "weights": weights,
               "normaliser": norm, "collect_run": source, "bc_from": bc_dir,
               "rm_from": rm_dir,
               "label_settlement": step1.get("label_settlement"),
               "n_actions": len(rows), "probes": {}, "warnings": []}
    probes = Probes(run, args, learner)
    if "bc" in stages:
        probes.play("untrained", None)

    # ------------------------------------------------------------ BC
    if "bc" in stages:
        bc_dir = run.path("bc")
        results["bc"] = train_bc(run, args, learner, train_rows, held_rows, lora, meta)
        probes.play("bc", "policy")
    elif bc_dir:
        learner.load("policy", bc_dir)
        run.log("policy from %s" % bc_dir)
        probes.play("bc_from", "policy")
    run.save_json("results.json.partial", results)

    # ------------------------------------------------------------ reward model
    if "rm" in stages:
        results["rm"] = train_rm(run, args, learner, train_rows, held_rows, lora, meta)
    elif rm_dir:
        learner.load("rm", rm_dir, trainable=False)
        results["rm"] = {"from": rm_dir,
                         "best": {k: rm_meta.get(k) for k in ("pair_rank", "mse", "step")}}
        run.log("reward model from %s (step %s, held-out pair-ranking %s)"
                % (rm_dir, rm_meta.get("step"), _f(rm_meta.get("pair_rank"))))
        trained_on = _name(rm_meta.get("collect_run") or source)
        if trained_on != _name(source):
            results["warnings"].append("the reward model was trained on the episodes of %s, "
                                       "GRPO's states are from %s" % (trained_on, _name(source)))
    if "rm" in results:
        pr = results["rm"]["best"]["pair_rank"]
        if pr is not None and pr < 0.6:
            results["warnings"].append(
                "the reward model orders actions of one held-out meeting correctly only "
                "%.0f%% of the time (0.5 = chance); GRPO follows its scores" % (100 * pr))
        if args.rm_gate and (pr is None or pr < args.rm_gate):
            results["warnings"].append("stopped before GRPO: held-out pair-ranking %s < "
                                       "--rm_gate %g" % (pr, args.rm_gate))
            stages = [x for x in stages if x != "grpo"]

    # ------------------------------------------------------------ GRPO
    if "grpo" in stages:
        learner.load("ref", bc_dir, trainable=False)
        learner.use("policy")
        states = [e for e in rows if e["label"] is not None]
        results["grpo"] = train_grpo(run, args, learner, states, scen, probes,
                                     dict(meta, bc=bc_dir))

    results["probes"] = probes.summary()
    results["warnings"] += probes.warnings()
    if learner.kind == "stub":
        results["warnings"].append("scripted stand-in (--llm mock): nothing was trained; "
                                   "losses and scores are made up")
    probes.store.finalise()
    if os.path.exists(run.path("results.json.partial")):
        os.remove(run.path("results.json.partial"))
    run.save_json("results.json", results)
    for w in results["warnings"]:
        run.log("WARNING: " + w)
    run.log("\n%s done -> %s" % (config.STEP2, run.dir))


# ================================================================ probes
class Probes:
    """Valid meetings played with the model as it is at each point of training."""

    def __init__(self, run, args, learner):
        self.run, self.args, self.learner = run, args, learner
        self.scenarios = evaluate.scenarios_for("valid", args.probe_meetings) \
            if args.probe_meetings else []
        self.store = runlog.Conversations(run)
        self.rows = {}

    def play(self, row, adapter):
        if not self.scenarios:
            return
        base = self.learner.base_view()
        model = base if adapter is None else self.learner.view(adapter)
        recs = evaluate.play_row(self.run, self.store, self.scenarios, "probe_" + row,
                                 self.args, base, self.args.who, model=model)
        self.rows[row] = evaluate.summarise(recs)
        t = self.rows[row]["metrics"]["total"]
        self.run.log("probe %s: pass rate %.3f, solved %.3f, settled %.3f (%d valid meetings)"
                     % (row, t["pass_rate"], t["solved"], t["settled"], len(recs)))
        names = list(self.rows)
        runlog.plot_bars(self.run.path("probes.png"),
                         "Probe meetings (%d valid) through training" % len(self.scenarios),
                         "score", names,
                         {c: [self.rows[n]["metrics"]["total"][c] or 0.0 for n in names]
                          for c in ("pass_rate", "solved", "settled")})

    def summary(self):
        return {"n_meetings": len(self.scenarios), "who": self.args.who,
                "student_temperature": self.args.student_temperature,
                "rows": {r: {"metrics": s["metrics"]["total"],
                             "info": s["info_metrics"]["total"],
                             "behaviour": s["behaviour"]} for r, s in self.rows.items()}}

    def warnings(self):
        out = []
        if self.rows:
            out.append("probe scores are %d valid meetings: a sanity check, not a result"
                       % len(self.scenarios))
        return out + evaluate.warnings_for(self.rows)


# ================================================================ BC
def train_bc(run, args, learner, train_rows, held_rows, lora, meta):
    learner.new("policy", lora)
    items = [e for e in train_rows]
    held = [e for e in held_rows]
    per_epoch = math.ceil(len(items) / args.bc_batch_size)
    total = args.bc_steps or per_epoch * args.bc_epochs
    epochs = math.ceil(total / per_epoch)
    warm = int(round(args.bc_warmup_ratio * total))
    lengths = learner.lengths(items)
    cut = sum(c for _, c in lengths)
    run.log("BC: %d actions (%d prompts longer than --cutoff_len lose their start), %d held "
            "out; %d optimiser steps, lr %g, batch %d, %d trainable parameters"
            % (len(items), cut, len(held), total, args.bc_lr, args.bc_batch_size,
               learner.n_trainable("policy")))
    learner.start_training("policy", args.bc_lr, total, warm, 0.0, args.max_grad_norm,
                           args.bc_scheduler, args.grad_checkpointing)
    log, evals, saved = [], [], []

    def held_out(step, epoch, when):
        loss = learner.bc_eval(held) if held else None
        evals.append({"step": step, "epoch": epoch, "when": when, "val_loss": loss})
        run.log("BC held-out loss %s: %s" % (when, "-" if loss is None else "%.4f" % loss))
        run.save_json("bc_eval_log.json", evals)
        return loss

    held_out(0, 0, "before training")
    step = 0
    for epoch in range(1, epochs + 1):
        order = list(items)
        random.Random(args.seed * 1000 + epoch).shuffle(order)
        for i in range(0, len(order), args.bc_batch_size):
            if step >= total:
                break
            step += 1
            stats = learner.bc_step(order[i:i + args.bc_batch_size])
            stats.update(step=step, epoch=epoch)
            log.append(stats)
            if step % 25 == 0 or step == total:
                run.log("BC step %d/%d  epoch %d  loss %.4f  grad %.3f  lr %.3g"
                        % (step, total, epoch, stats["loss"], stats["grad_norm"], stats["lr"]))
            if not math.isfinite(stats["loss"]):
                run.save_json("bc_train_log.json", log)
                raise SystemExit("BC loss stopped being finite at step %d" % step)
        run.save_json("bc_train_log.json", log)
        loss = held_out(step, epoch, "end of epoch %d" % epoch)
        path = run.path(os.path.join("checkpoints", "bc_epoch%d" % epoch))
        learner.save("policy", path, dict(meta, stage="bc", epoch=epoch, step=step,
                                          val_loss=loss))
        saved.append({"name": "bc_epoch%d" % epoch, "path": path, "epoch": epoch,
                      "val_loss": loss})
    scored = [c for c in saved if c["val_loss"] is not None]
    best = min(scored, key=lambda c: (c["val_loss"], c["epoch"])) if scored and not \
        args.bc_steps else saved[-1]
    _copy(best["path"], run.path("bc"))
    if best is not saved[-1]:
        learner.restore("policy", run.path("bc"))
    run.log("bc/ = %s" % best["name"])
    runlog.plot_lines(run.path("bc_loss.png"), "Behaviour cloning", "optimiser step", "loss",
                      {"train (moving avg)": ([x["step"] for x in log],
                                              runlog.moving_average([x["loss"] for x in log],
                                                                    25)),
                       "held-out": ([x["step"] for x in evals],
                                    [x["val_loss"] or 0 for x in evals])})
    return {"actions": len(items), "held_out": len(held), "truncated_prompts": cut,
            "steps": total, "evals": evals, "checkpoints": saved, "chosen": best["name"]}


# ================================================================ reward model
def train_rm(run, args, learner, train_rows, held_rows, lora, meta):
    items = [e for e in train_rows if e["label"] is not None]
    held = [e for e in held_rows if e["label"] is not None]
    if not items:
        raise SystemExit("no labelled actions to train the reward model on")
    learner.new("rm", lora, head=True)
    total = args.rm_steps
    warm = int(round(args.rm_warmup_ratio * total))
    run.log("reward model: %d labelled actions (%d held out), %d steps of %d, lr %g, label "
            "mean %.3f sd %.3f" % (len(items), len(held), total, args.rm_batch_size,
                                   args.rm_lr, statistics.mean(e["label"] for e in items),
                                   statistics.pstdev(e["label"] for e in items)))
    learner.start_training("rm", args.rm_lr, total, warm, 0.0, args.max_grad_norm,
                           args.rm_scheduler, args.grad_checkpointing)
    log, evals = [], []
    best = {"pair_rank": None, "mse": None, "step": None}
    rng = random.Random(args.seed)
    order, pos = [], 0
    mean_label = statistics.mean(e["label"] for e in items)
    baseline_mse = statistics.mean((e["label"] - mean_label) ** 2 for e in held) if held else None

    def evaluate_now(step):
        preds = learner.rm_score(held) if held else []
        mse = statistics.mean((p - e["label"]) ** 2 for p, e in zip(preds, held)) \
            if held else None
        pr = labels.pair_rank(held, preds) if held else None
        evals.append({"step": step, "mse": mse, "pair_rank": pr,
                      "mse_of_predicting_the_mean": baseline_mse})
        run.log("RM held-out at step %d: MSE %s (predicting the mean: %s), pair-ranking %s"
                % (step, _f(mse), _f(baseline_mse), _f(pr)))
        run.save_json("rm_eval_log.json", evals)
        better = best["step"] is None or (pr is not None and
                                          (best["pair_rank"] is None or pr > best["pair_rank"]))
        if better and step > 0:
            best.update(pair_rank=pr, mse=mse, step=step)
            learner.save("rm", run.path("rm"), dict(meta, stage="rm", step=step, mse=mse,
                                                    pair_rank=pr))
            run.save_json("rm_predictions.json", [
                {"uid": e["uid"], "t": e["t"], "role": e["role"], "label": e["label"],
                 "r": e["r"], "prediction": p, "action": e["target"]}
                for e, p in zip(held, preds)])

    evaluate_now(0)
    for step in range(1, total + 1):
        batch = []
        while len(batch) < args.rm_batch_size:
            if pos >= len(order):
                order, pos = list(items), 0
                rng.shuffle(order)
            batch.append(order[pos])
            pos += 1
        stats = learner.rm_step(batch)
        stats["step"] = step
        log.append(stats)
        if step % 100 == 0 or step == total:
            run.log("RM step %d/%d  loss %.4f  grad %.3f  lr %.3g"
                    % (step, total, stats["loss"], stats["grad_norm"], stats["lr"]))
        if not math.isfinite(stats["loss"]):
            run.save_json("rm_train_log.json", log)
            raise SystemExit("reward-model loss stopped being finite at step %d" % step)
        if step % args.rm_eval_steps == 0 or step == total:
            run.save_json("rm_train_log.json", log)
            evaluate_now(step)
    if best["step"] is None:                         # no held-out set: keep the last
        learner.save("rm", run.path("rm"), dict(meta, stage="rm", step=total))
        best["step"] = total
    elif best["step"] != total:
        learner.restore("rm", run.path("rm"))
    run.log("rm/ = step %s (held-out pair-ranking %s)" % (best["step"], _f(best["pair_rank"])))
    runlog.plot_lines(run.path("rm_loss.png"), "Reward model (MSE)", "step", "loss",
                      {"train (moving avg)": ([x["step"] for x in log],
                                              runlog.moving_average([x["loss"] for x in log],
                                                                    100)),
                       "held-out": ([x["step"] for x in evals],
                                    [x["mse"] or 0 for x in evals])})
    runlog.plot_lines(run.path("rm_eval.png"), "Reward model on held-out meetings", "step",
                      "share of pairs in the right order",
                      {"pair-ranking": ([x["step"] for x in evals],
                                        [x["pair_rank"] or 0 for x in evals]),
                       "chance": ([x["step"] for x in evals], [0.5] * len(evals))})
    return {"actions": len(items), "held_out": len(held), "steps": total, "evals": evals,
            "best": best, "mse_of_predicting_the_mean": baseline_mse}


def _f(x):
    return "-" if x is None else "%.4f" % x


# ================================================================ GRPO
def canonical(state, text, scen, max_reveals):
    """A candidate reply -> the action the meeting would record, as the reward model
    sees actions. -> (action text, extra info)."""
    if state["kind"] == "settle":
        settlement = meeting.parse_settlement(text)
        if settlement is None:
            return meeting.clean_text(text), {"settled": False}
        return json.dumps(settlement, ensure_ascii=False), {"settled": True,
                                                            "settlement": settlement}
    if state["role"] == "chair":
        return meeting.clean_text(text), {}
    say, accepted, problems = meeting.parse_advisor_reply(
        scen[state["uid"]], state["agent"], state["revealed"], text, max_reveals)
    return json.dumps({"say": say, "reveal": accepted}, ensure_ascii=False), \
        {"reveal": accepted, "problems": problems}


def score_candidates(learner, state, actions, infos, scen, args):
    if state["kind"] == "settle" and args.settle_reward == "verifier":
        out = []
        for info in infos:
            res = verifier.score(scen[state["uid"]], info.get("settlement"),
                                 set(state["revealed"]))
            out.append(res["checks_frac"])
        return out
    return learner.rm_score([{"messages": state["messages"], "target": a} for a in actions])


def train_grpo(run, args, learner, states, scen, probes, meta):
    n_per_epoch = min(len(states), args.grpo_max_states) if args.grpo_max_states \
        else len(states)
    per_epoch = math.ceil(n_per_epoch / args.grpo_batch_states)
    total = per_epoch * args.grpo_epochs
    run.log("GRPO: %d states per epoch, %d epochs, %d steps of %d states x %d candidates, "
            "lr %g, beta %g, temperature %g"
            % (n_per_epoch, args.grpo_epochs, total, args.grpo_batch_states,
               args.num_generations, args.grpo_lr, args.beta, args.grpo_temperature))
    learner.start_training("policy", args.grpo_lr, total, 0, 0.0, args.max_grad_norm,
                           args.grpo_scheduler, args.grad_checkpointing)
    log, saved = [], []
    samples = open(run.path("grpo_samples.jsonl"), "w", encoding="utf-8")
    step = 0
    max_tokens = {"chair": args.chair_max_tokens, "other": args.advisor_max_tokens,
                  "settle": args.settle_max_tokens}
    try:
        for epoch in range(1, args.grpo_epochs + 1):
            order = list(states)
            random.Random(args.seed * 7919 + epoch).shuffle(order)
            order = order[:n_per_epoch]
            for i in range(0, len(order), args.grpo_batch_states):
                step += 1
                groups, rewards, spreads, skipped, lengths = [], [], [], 0, []
                batch = order[i:i + args.grpo_batch_states]
                sampled = learner.sample_many(
                    [(s["messages"], max_tokens["settle" if s["kind"] == "settle"
                                                else s["role"]]) for s in batch],
                    args.num_generations, args.grpo_temperature, args.grpo_top_p, 0, "policy")
                for state, cands in zip(batch, sampled):
                    acts, infos = zip(*[canonical(state, text, scen, args.max_reveals_per_turn)
                                        for text, _ in cands])
                    scores = score_candidates(learner, state, acts, infos, scen, args)
                    learner.use("policy")
                    mean = statistics.mean(scores)
                    sd = statistics.stdev(scores) if len(scores) > 1 else 0.0
                    rewards += scores
                    spreads.append(max(scores) - min(scores))
                    lengths += [len(ids) if ids is not None else len(t.split())
                                for t, ids in cands]
                    if step % args.samples_every == 0:
                        for (text, _), a, info, sc in zip(cands, acts, infos, scores):
                            samples.write(json.dumps({
                                "step": step, "epoch": epoch, "uid": state["uid"],
                                "t": state["t"], "agent": state["agent"], "role": state["role"],
                                "kind": state["kind"], "reply": text, "action": a,
                                "reveal": info.get("reveal"), "score": sc,
                                "advantage": (sc - mean) / (sd + 1e-4),
                                "recorded_action": state["target"],
                                "recorded_label": state["label"]}, ensure_ascii=False) + "\n")
                    if max(scores) - min(scores) < 1e-9:
                        skipped += 1
                        continue
                    groups.append((state["messages"],
                                   [(ids, (sc - mean) / (sd + 1e-4))
                                    for (_, ids), sc in zip(cands, scores) if ids is not None]
                                   if learner.kind != "stub" else
                                   [(None, (sc - mean) / (sd + 1e-4)) for sc in scores]))
                samples.flush()
                stats = learner.grpo_step(groups, args.beta)
                stats.update(step=step, epoch=epoch, reward_mean=statistics.mean(rewards),
                             reward_spread=statistics.mean(spreads),
                             groups_skipped=skipped,
                             groups=len(order[i:i + args.grpo_batch_states]),
                             completion_length=statistics.mean(lengths))
                log.append(stats)
                if step % 10 == 0 or step == total:
                    run.log("GRPO step %d/%d  epoch %d  reward %.4f  spread %.4f  skipped %d/%d"
                            "  kl %.4f  loss %.4f  lr %.3g  length %.1f"
                            % (step, total, epoch, stats["reward_mean"], stats["reward_spread"],
                               skipped, stats["groups"], stats["kl"], stats["loss"],
                               stats["lr"], stats["completion_length"]))
                    run.save_json("grpo_log.json", log)
                if not math.isfinite(stats["loss"]):
                    run.save_json("grpo_log.json", log)
                    raise SystemExit("GRPO loss stopped being finite at step %d" % step)
            run.save_json("grpo_log.json", log)
            name = "grpo_epoch%d" % epoch
            path = run.path(os.path.join("checkpoints", name))
            learner.save("policy", path, dict(meta, stage="grpo", epoch=epoch, step=step))
            saved.append({"name": name, "path": path, "epoch": epoch, "step": step})
            run.log("saved %s" % path)
            probes.play(name, "policy")
    finally:
        samples.close()
    _copy(saved[-1]["path"], run.path("grpo"))
    xs = [x["step"] for x in log]
    runlog.plot_lines(run.path("grpo_reward.png"), "GRPO: reward-model score of the candidates",
                      "step", "score",
                      {"mean (moving avg)": (xs, runlog.moving_average(
                          [x["reward_mean"] for x in log], 25)),
                       "spread in a group (moving avg)": (xs, runlog.moving_average(
                           [x["reward_spread"] for x in log], 25))})
    runlog.plot_lines(run.path("grpo_kl.png"), "GRPO: KL to the BC policy, loss", "step", "",
                      {"KL": (xs, runlog.moving_average([x["kl"] for x in log], 25)),
                       "loss": (xs, runlog.moving_average([x["loss"] for x in log], 25))})
    skipped = sum(x["groups_skipped"] for x in log)
    groups = sum(x["groups"] for x in log)
    first, last = log[:max(1, len(log) // 10)], log[-max(1, len(log) // 10):]
    return {"states": len(states), "steps": total, "checkpoints": saved,
            "chosen": saved[-1]["name"], "groups_skipped": skipped, "groups": groups,
            "reward_first_tenth": statistics.mean(x["reward_mean"] for x in first),
            "reward_last_tenth": statistics.mean(x["reward_mean"] for x in last),
            "kl_last_tenth": statistics.mean(x["kl"] for x in last)}


def _name(path):
    """The last folder of a path written on this machine or on another."""
    return path.replace("\\", "/").rstrip("/").split("/")[-1]


def stage_of(name, stage):
    """The bc/ or rm/ folder of another step-2 run, given by run name or folder. The run may
    have been stopped later on, but this stage must have been finished."""
    for path in (name, os.path.join(name, stage),
                 os.path.join(config.HERE, "runs", config.STEP2, name, stage)):
        if os.path.exists(os.path.join(path, student_mod.META)):
            break
    else:
        raise SystemExit("no finished %s/ in %s (looked for %s)"
                         % (stage, name, os.path.join(path, student_mod.META)))
    done_in = os.path.dirname(os.path.abspath(path))
    if not runlog.same_dataset(done_in):
        raise SystemExit("%s was made on another version of the dataset" % path)
    log = os.path.join(done_in, "rm_train_log.json")
    if stage == "rm" and os.path.exists(log):       # rm/ is written during the stage too
        with open(log, encoding="utf-8") as f:
            step = json.load(f)[-1]["step"]
        with open(os.path.join(done_in, "config.json"), encoding="utf-8") as f:
            total = json.load(f)["config"]["rm_steps"]
        if step < total:
            raise SystemExit("the reward model in %s stopped at step %d of %d: train it "
                             "again" % (path, step, total))
    return path


def _copy(src, dst):
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst)


if __name__ == "__main__":
    main()
