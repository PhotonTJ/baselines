"""STEP 1 of 4 - fit the planner to change nothing (self-cloning, paper section 5.1).

    python step1_selfclone.py --run_name selfclone --llm Qwen/Qwen3-8B --corpus_episodes 1 --upmap pca --action_dim 64 --n_prefix 2 --planner_hidden 4096 --clone_lr 1e-3 --clone_epochs 10 --clone_batch 16 --val_size 0.1 --temperature 0.8 --top_p 0.95 --top_k 20 --advisor_max_tokens 160 --chair_max_tokens 96 --settle_max_tokens 768 --probe_meetings 10 --seed 1

  1. the corpus: --corpus_episodes plain meetings per train scenario (720), nobody steered,
     sampled like every baseline's meetings;
  2. the up-mapping W: the first 64 principal components of the token embeddings (decision
     D7); with --upmap selfclone a linear map that is fitted in 3;
  3. the planner, on the chair's own utterances (the settlement included): state -> action
     -> prefix, and the negative log-likelihood of the utterance with that prefix in front
     of the prompt (Eq. 5). The language model is frozen; the gradient passes through it.
     Held out: --val_size of the scenarios. The epoch with the lowest held-out NLL is kept.

How good a clone is: the held-out NLL with the prefix against the one WITHOUT (the target is
equality), and the probe meetings before and after.

Writes runs/step1_selfclone/<run_name>/:
    planner/             planner.json base.pt head.pt (the RL head, still zero)
    conversations.json   the corpus (arm "corpus") and the probe meetings (arms
                         "probe_unsteered", "probe_selfclone")
    results.json         corpus scores; NLL before, after, without prefix; the length of the
                         prefix against a word embedding's; the probes; warnings
    clone_train_log.json  clone_eval_log.json
    clone_loss.png  fidelity.png  action_norms.png  probes.png
    config.json  log.txt
A run that died resumes with the same --run_name: finished meetings are kept, and the
training continues after the last finished epoch.
"""
import os
import random

import config
import episode
import evaluate
import info_metrics
import localmodel
import metrics
import planner as planner_mod
import runlog
import steering

STATES, CHECKPOINT = "states.pt", "clone_checkpoint.pt"


def main():
    ap = config.parser(__doc__.split("\n\n")[0], ["model", "meeting", "clone", "play", "probe"])
    args = config.parse(ap)
    run = runlog.Run(config.HERE, config.STEP1, args.run_name or "selfclone",
                     config.as_dict(args))
    runlog.set_seed(args.seed)
    steerer = steering.make(args.llm, args)
    if args.upmap == "pca" and args.action_dim > steerer.d_model:
        raise SystemExit("--action_dim %d: the embeddings of %s have only %d components"
                         % (args.action_dim, args.llm, steerer.d_model))
    scenarios = evaluate.scenarios_for("train", args.limit)
    store = runlog.Conversations(run)
    if not store.records and os.path.exists(run.path("conversations.json")):
        store.records = run.load_json("conversations.json")    # finished, then reopened

    records = play_corpus(run, store, steerer, scenarios, args)
    examples = corpus_examples(records, scenarios, args)
    train, held = split(examples, args.val_size, args.seed)
    run.log("%d utterances to clone (%d to fit, %d held out: %d scenarios)"
            % (len(examples), len(train), len(held), len({e["uid"] for e in held})))
    prepare(run, steerer, examples, args)

    plan, upmap_info = new_planner(run, steerer, examples, args)
    probes = evaluate.Probes(run, store, args, steerer)
    probes.play("unsteered")
    fit = train_clone(run, steerer, plan, train, held, args)
    plan.reset_head(args.seed)
    plan.save(run.path("planner"), {"fitted_by": run.name})
    probes.play("selfclone", plan, "clone")
    store.finalise()

    lengths = prefix_lengths(steerer, plan, held or train, args)
    results = {"step": config.STEP1, "llm": args.llm, "steer": args.steer,
               "n_episodes": len(records),
               "corpus": {"metrics": metrics.summarise(records),
                          "info_metrics": info_metrics.summarise(records),
                          "behaviour": evaluate.behaviour(records),
                          "model_output_problems": evaluate.problems(records)},
               "cloned": {"utterances": len(examples), "fit": len(train),
                          "held_out": len(held),
                          "by_kind": {k: sum(e["kind"] == k for e in examples)
                                      for k in ("say", "settle", "advisor")},
                          "mean_tokens": sum(len(e["target"]) for e in examples)
                          / len(examples)},
               "up_mapping": upmap_info, "planner_parameters": plan.n_parameters(),
               "self_clone": fit, "lengths": lengths, "probes": probes.summary()}
    results["warnings"] = warnings(results, args)
    run.save_json("results.json", results)
    for name in (STATES, CHECKPOINT):
        if os.path.exists(run.path(name)):
            os.remove(run.path(name))
    for w in results["warnings"]:
        run.log("WARNING: " + w)
    run.log("\n%s done -> %s" % (config.STEP1, run.dir))


# ================================================================ the corpus
def play_corpus(run, store, steerer, scenarios, args):
    done = store.keys()
    jobs = [{"key": "corpus|%s|%d" % (s["uid"], k), "seed_key": "%s|%d" % (s["uid"], k),
             "scenario": s, "k": k}
            for s in scenarios for k in range(args.corpus_episodes)]
    todo = [j for j in jobs if j["key"] not in done]
    run.log("corpus: %d unsteered episodes by %s (%d already done)"
            % (len(jobs), args.llm, len(jobs) - len(todo)))
    count = [len(jobs) - len(todo)]

    def one(job):
        record, _ = episode.play(job["scenario"], steerer, config.meeting_config(args))
        record.update(arm="corpus", episode=job["k"], key=job["key"])
        return record

    def finished(job, record):
        store.add(record)
        count[0] += 1
        run.log("[corpus %d/%d] %s" % (count[0], len(jobs), evaluate.one_line(record)))

    evaluate.run_many(todo, one, localmodel.workers(args.workers, steerer), finished,
                      seed=args.seed)
    return [r for r in store.records if r["arm"] == "corpus"]


def corpus_examples(records, scenarios, args):
    by_uid = {s["uid"]: s for s in scenarios}
    out = []
    for r in records:
        for e in episode.own_utterances(by_uid[r["uid"]], r, args.steer,
                                        not args.plain_settlement):
            e["id"] = "%s|%d" % (r["key"], e["t"])
            out.append(e)
    if not out:
        raise SystemExit("the corpus holds no utterance to clone")
    return out


def split(examples, share, seed):
    """Whole scenarios on one side or the other. -> (to fit, held out)"""
    uids = sorted({e["uid"] for e in examples})
    random.Random(seed).shuffle(uids)
    n = min(len(uids) - 1, max(1, round(share * len(uids)))) if share > 0 else 0
    out = set(uids[:n])
    return [e for e in examples if e["uid"] not in out], \
        [e for e in examples if e["uid"] in out]


def prepare(run, steerer, examples, args):
    """Tokens and states. The states are the same in every epoch (the model is frozen and
    the state is read without a prefix), so they are computed once."""
    import torch
    cap = {"say": args.chair_max_tokens, "settle": args.settle_max_tokens,
           "advisor": args.advisor_max_tokens}
    for e in examples:
        e["ids"] = steerer.codec.prompt_ids(e["messages"])
        e["target"] = steerer.target_ids(e["reply"], cap[e["kind"]])
    saved = {}
    if os.path.exists(run.path(STATES)):
        saved = torch.load(run.path(STATES), map_location="cpu")
    if set(saved) != {e["id"] for e in examples}:
        run.log("reading %d states" % len(examples))
        saved = {}

        def read(e, state):
            saved[e["id"]] = state
            if len(saved) % 200 == 0 or len(saved) == len(examples):
                run.log("  %d of %d states read" % (len(saved), len(examples)))
        localmodel.run_jobs(examples, lambda e: steerer.state(e["ids"]),
                            localmodel.workers(args.workers, steerer), read)
        torch.save(saved, run.path(STATES + ".tmp"))
        os.replace(run.path(STATES + ".tmp"), run.path(STATES))
    for e in examples:
        e["state"] = saved[e["id"]]


def new_planner(run, steerer, examples, args):
    import torch
    meta = {"llm": args.llm, "d_state": steerer.d_state, "d_model": steerer.d_model,
            "action_dim": args.action_dim, "n_prefix": args.n_prefix,
            "hidden": args.planner_hidden, "upmap": args.upmap, "max_delta": args.max_delta,
            "steer": args.steer, "steer_settlement": not args.plain_settlement}
    comps, info = None, {"kind": args.upmap}
    if args.upmap == "pca":
        comps, share = planner_mod.principal_components(steerer.embedding_matrix(),
                                                        args.action_dim)
        info.update(components=args.action_dim, share_of_embedding_variance=round(share, 4))
        run.log("W = the first %d principal components of the token embeddings (%.1f%% of "
                "their variance)" % (args.action_dim, 100 * share))
    torch.manual_seed(args.seed)
    plan = planner_mod.Planner(meta, comps, steerer.device)
    plan.set_stats(torch.stack([e["state"] for e in examples]))
    return plan, info


# ================================================================ the fit
def held_out_nll(steerer, plan, rows):
    """Mean over utterances of the NLL per token. plan None: no prefix."""
    import torch
    by = {}
    with torch.no_grad():
        for e in rows:
            prefix = None if plan is None else plan.prefix(plan.clone_action(e["state"]))
            by.setdefault(e["kind"], []).append(
                float(steerer.clone_nll(e["ids"], e["target"], prefix)))
    every = [x for xs in by.values() for x in xs]
    out = {"all": sum(every) / len(every)}
    out.update({k: sum(xs) / len(xs) for k, xs in sorted(by.items())})
    return out


def train_clone(run, steerer, plan, train, held, args):
    import torch
    params = plan.stage1_parameters()
    opt = torch.optim.AdamW(params, lr=args.clone_lr)
    per_epoch = -(-len(train) // args.clone_batch)
    total = max(1, per_epoch * args.clone_epochs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: max(0.0, 1 - i / total))
    judge = held or train
    log = {"epoch": 0, "step": 0, "train": [], "eval": [], "best": None, "best_state": None}
    if os.path.exists(run.path(CHECKPOINT)):
        ck = torch.load(run.path(CHECKPOINT), map_location="cpu", weights_only=False)
        plan.load_base(ck["base"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        log, plain = ck["log"], ck["plain"]
        run.log("continuing after epoch %d" % log["epoch"])
    else:
        plain = held_out_nll(steerer, None, judge)
        before = held_out_nll(steerer, plan, judge)
        log["eval"].append({"epoch": 0, "nll": before})
        run.log("held-out NLL per token: %.4f without prefix, %.4f with the untrained "
                "planner's" % (plain["all"], before["all"]))

    checkpointing = not args.no_grad_checkpointing
    for ep in range(log["epoch"] + 1, args.clone_epochs + 1):
        order = list(train)
        random.Random(args.seed * 1000 + ep).shuffle(order)
        steerer.clone_mode(True, checkpointing)
        for i in range(0, len(order), args.clone_batch):
            batch = order[i:i + args.clone_batch]
            opt.zero_grad(set_to_none=True)
            nll = norm = 0.0
            for e in batch:
                action = plan.clone_action(e["state"])
                loss = steerer.clone_nll(e["ids"], e["target"], plan.prefix(action))
                (loss / len(batch)).backward()
                nll += float(loss.detach()) / len(batch)
                norm += float(action.detach().norm()) / len(batch)
            if nll != nll or nll == float("inf"):
                raise SystemExit("the self-clone loss is %s at step %d: lower --clone_lr or "
                                 "set --clone_max_grad_norm" % (nll, log["step"] + 1))
            grad = float(torch.nn.utils.clip_grad_norm_(
                params, args.clone_max_grad_norm or float("inf")))
            log["step"] += 1
            log["train"].append({"step": log["step"], "epoch": ep, "nll": nll,
                                 "action_norm": norm, "grad_norm": grad,
                                 "lr": sched.get_last_lr()[0]})
            opt.step()
            sched.step()
            if log["step"] % 10 == 0:
                run.log("  epoch %d step %d/%d  nll %.4f  action norm %.2f"
                        % (ep, log["step"], total, nll, norm))
        steerer.clone_mode(False, checkpointing)
        now = held_out_nll(steerer, plan, judge)
        log["eval"].append({"epoch": ep, "nll": now})
        log["epoch"] = ep
        if log["best"] is None or now["all"] < log["best"]["nll"]["all"]:
            log["best"] = {"epoch": ep, "nll": now}
            log["best_state"] = plan.base_state()
        run.log("epoch %d: held-out NLL %.4f (%+.4f against no prefix), best epoch %d"
                % (ep, now["all"], now["all"] - plain["all"], log["best"]["epoch"]))
        tmp = run.path(CHECKPOINT + ".tmp")
        torch.save({"base": plan.base_state(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "log": log, "plain": plain}, tmp)
        os.replace(tmp, run.path(CHECKPOINT))
    if log["best_state"] is not None:
        plan.load_base(log["best_state"])

    run.save_json("clone_train_log.json", log["train"])
    run.save_json("clone_eval_log.json", {"without_prefix": plain, "epochs": log["eval"]})
    steps = [x["step"] for x in log["train"]]
    runlog.plot_lines(run.path("clone_loss.png"), "Self-clone: NLL of the model's own "
                      "utterances", "optimiser step", "NLL per token",
                      {"fit (moving average of 10)": (steps, runlog.moving_average(
                          [x["nll"] for x in log["train"]], 10))})
    eps = [x["epoch"] for x in log["eval"]]
    runlog.plot_lines(run.path("fidelity.png"), "Self-clone against the plain model "
                      "(held-out)", "epoch", "NLL per token",
                      {"with the prefix": (eps, [x["nll"]["all"] for x in log["eval"]]),
                       "no prefix (the target)": (eps, [plain["all"]] * len(eps))})
    runlog.plot_lines(run.path("action_norms.png"), "Length of the action", "optimiser step",
                      "norm", {"action": (steps, [x["action_norm"] for x in log["train"]])})
    best = log["best"] or {"epoch": 0, "nll": log["eval"][0]["nll"]}
    return {"epochs": args.clone_epochs, "steps": log["step"], "kept_epoch": best["epoch"],
            "judged_on": "held-out scenarios" if held else "the fitted rows (none held out)",
            "nll_without_prefix": plain, "nll_untrained_planner": log["eval"][0]["nll"],
            "nll_self_clone": best["nll"],
            "gap_to_no_prefix": best["nll"]["all"] - plain["all"]}


def prefix_lengths(steerer, plan, rows, args):
    """The prefix against what the model normally reads, and against step 2's noise."""
    import torch
    with torch.no_grad():
        acts = torch.stack([plan.clone_action(e["state"]) for e in rows])
        pre = torch.stack([plan.prefix(a).norm(dim=-1).mean() for a in acts])
        emb = steerer.embedding_matrix().norm(dim=-1)
        unit = torch.nn.functional.normalize(acts, dim=-1)
        n = len(rows)
        cos = float(((unit.sum(0) ** 2).sum() - n) / (n * (n - 1))) if n > 1 else None
    return {"action": float(acts.norm(dim=-1).mean()), "prefix_vector": float(pre.mean()),
            "word_embedding_median": float(emb.median()),
            "exploration_noise_in_step_2": args.explore_sigma * args.action_dim ** 0.5,
            "mean_cosine_between_actions": cos}


def warnings(results, args):
    out = []
    fit, ln = results["self_clone"], results["lengths"]
    if fit["gap_to_no_prefix"] > 0.02:
        out.append("the self-clone is not the plain model: held-out NLL %.4f with the prefix, "
                   "%.4f without" % (fit["nll_self_clone"]["all"],
                                     fit["nll_without_prefix"]["all"]))
    if fit["kept_epoch"] == args.clone_epochs and args.clone_epochs > 1:
        out.append("the last epoch was the best one: more --clone_epochs may still help")
    ratio = ln["prefix_vector"] / max(1e-9, ln["word_embedding_median"])
    if not 0.1 <= ratio <= 10:
        out.append("a prefix vector is %.2g times as long as a word embedding" % ratio)
    if args.upmap == "pca" and \
            ln["exploration_noise_in_step_2"] < 0.1 * ln["word_embedding_median"]:
        out.append("step 2's noise (length %.2f) is small against a word embedding (%.2f): "
                   "the buffer may explore little" % (ln["exploration_noise_in_step_2"],
                                                      ln["word_embedding_median"]))
    if (ln["mean_cosine_between_actions"] or 0) > 0.95:
        out.append("the clone emits nearly the same action for every state (cosine %.2f)"
                   % ln["mean_cosine_between_actions"])
    rows = results["probes"]["rows"]
    if "selfclone" in rows:
        t = {r: rows[r]["metrics"]["total"] for r in rows}
        if t["selfclone"]["settled"] < t["unsteered"]["settled"] - 0.1:
            out.append("the self-cloned prefix breaks settlements: %.2f settled against %.2f"
                       % (t["selfclone"]["settled"], t["unsteered"]["settled"]))
    if args.steer == "all":
        out.append("--steer all: not comparable with the baselines that change only the chair")
    if args.llm in ("mock", "tiny"):
        out.append("--llm %s is a test model: the numbers mean nothing" % args.llm)
    return out


if __name__ == "__main__":
    main()
