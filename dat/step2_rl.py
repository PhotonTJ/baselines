"""STEP 2 of 4 - explore around the clone, then offline RL (paper section 5.2, Appendix B).

    python step2_rl.py --run_name dat --clone_run selfclone --buffer_episodes 2880 --explore_sigma 0.25 --collect_temperature 0 --reward pass_rate --alpha 2.5 --gamma 0.99 --tau 0.005 --policy_noise 0.2 --noise_clip 0.5 --policy_freq 2 --batch_size 1024 --critic_lr 1e-5 --actor_lr 1e-6 --rl_steps 750 --max_delta 1.0 --save_every 150 --critic_check 0.1 --probe_meetings 10 --seed 1

  collect   --buffer_episodes meetings on the train scenarios (2,880 = 4 each, decision D6).
            Every chair action is the clone's plus N(0, --explore_sigma) noise per
            dimension; the steered chair writes at temperature 0, the others are sampled.
            State, action, reward of every chair action go into buffer.npz.
  train     TD3+BC on the buffer (td3bc.py): only the RL head is trained, no model is
            called. A checkpoint every --save_every critic steps. Before it, a throw-away
            run tests the critic on scenarios it has not seen (--critic_check).

--stages collect,train does both. --stages train --buffer_run <an earlier step-2 run> trains
again on that run's buffer (another --alpha, say) without playing anything but the probes.

Writes runs/step2_rl/<run_name>/:
    buffer.npz           the transitions (td3bc.py describes the columns)
    conversations.json   the buffer's meetings (arm "buffer"; every steered turn carries
                         "dat": its action, the action's length, its distance from the
                         clone) and the probe meetings before and after the RL
    planner/             the planner with the LAST RL head
    checkpoints/rl_stepN/head.pt   every checkpoint (step 3 plays them and picks one)
    rl_train_log.json  rl_eval_log.json
    results.json         rewards, what the noise did, the critic check, losses, Q values, how
                         far the RL moved the actions, the probes, warnings
    buffer_rewards.png  critic_check.png  rl_loss.png  q_values.png  action_shift.png
    probes.png  config.json  log.txt
A run that died resumes with the same --run_name.
"""
import json
import os
import random
import shutil

import config
import episode
import evaluate
import info_metrics
import localmodel
import metrics
import planner as planner_mod
import runlog
import steering
import td3bc

PARTS, BUFFER = "buffer_parts", "buffer.npz"


def main():
    ap = config.parser(__doc__.split("\n\n")[0],
                       ["model", "meeting", "buffer", "rl", "play", "probe"])
    ap.set_defaults(llm="")
    g = ap.add_argument_group("step 2")
    g.add_argument("--clone_run", default="latest", help="a step-1 run, or 'latest'")
    g.add_argument("--stages", default="collect,train")
    g.add_argument("--buffer_run", default="",
                   help="--stages train: the step-2 run whose buffer and clone to use")
    args = config.parse(ap)
    stages = [s for s in args.stages.split(",") if s]
    if not stages or set(stages) - {"collect", "train"}:
        raise SystemExit("--stages: collect, train or collect,train")
    if ("collect" in stages) == bool(args.buffer_run):
        raise SystemExit("--buffer_run goes with --stages train, and only with it")
    if args.rl_steps < 1 or args.save_every < 1 or args.buffer_episodes < 1:
        raise SystemExit("--rl_steps, --save_every and --buffer_episodes must be at least 1")

    source = runlog.find_run(config.HERE, config.STEP2, args.buffer_run) if args.buffer_run \
        else runlog.find_run(config.HERE, config.STEP1, args.clone_run)
    plan = planner_mod.load(os.path.join(source, "planner"))
    args.llm = config.planner_llm(args, plan)
    cfg = config.as_dict(args)
    cfg["source_dir"] = source
    run = runlog.Run(config.HERE, config.STEP2, args.run_name or "dat", cfg)
    runlog.set_seed(args.seed)

    steerer, note = None, None
    if "collect" in stages or args.probe_meetings:
        steerer = steering.make(args.llm, args)
        note = planner_mod.check_fits(plan, steerer)
        plan.to(steerer.device)
    else:
        import torch
        plan.to("cuda" if torch.cuda.is_available() else "cpu")
    plan.meta["max_delta"] = args.max_delta
    plan.reset_head(args.seed)
    store = runlog.Conversations(run)
    if not store.records and os.path.exists(run.path("conversations.json")):
        store.records = run.load_json("conversations.json")
    results = {"step": config.STEP2, "llm": args.llm, "stages": stages, "source": source,
               "warnings": [note] if note else []}

    if "collect" in stages:
        records = collect(run, store, steerer, plan, args)
        buf = build_buffer(run, records)
        plan.save(run.path("planner"), {"clone_run": source})
        results["buffer"] = describe_buffer(run, records, buf, args)
    else:
        buf = load_buffer(source)
        shutil.copyfile(os.path.join(source, BUFFER), run.path(BUFFER))
        with open(os.path.join(source, "results.json"), encoding="utf-8") as f:
            results["buffer"] = dict(json.load(f)["buffer"], collected_by=source)

    probes = evaluate.Probes(run, store, args, steerer)
    if "train" in stages:
        probes.play("selfclone", plan, "clone")
        results.update(train(run, plan, buf, args))
        plan.save(run.path("planner"), {"clone_run": source, "rl_run": run.name,
                                        "rl_steps": args.rl_steps})
        probes.play("dat", plan, "rl")
    results["probes"] = probes.summary()
    store.finalise()
    results["warnings"] += warnings(results, args)
    run.save_json("results.json", results)
    shutil.rmtree(run.path(PARTS), ignore_errors=True)
    for w in results["warnings"]:
        run.log("WARNING: " + w)
    run.log("\n%s done -> %s" % (config.STEP2, run.dir))


# ================================================================ the buffer
def part_name(key):
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in key) + ".npz"


def collect(run, store, steerer, plan, args):
    """Play the buffer's meetings. A meeting's transitions are written before its record, so
    a record in the store always has them."""
    import numpy as np
    import torch
    scenarios = evaluate.scenarios_for("train", args.limit)
    jobs = []
    for i in range(args.buffer_episodes):
        s, k = scenarios[i % len(scenarios)], i // len(scenarios)
        key = "buffer|%s|%d" % (s["uid"], k)
        jobs.append({"key": key, "seed_key": key, "scenario": s, "k": k})
    done = store.keys()
    todo = [j for j in jobs if j["key"] not in done]
    run.log("buffer: %d episodes on %d train scenarios (%d already done), noise %g per "
            "dimension, chair at temperature %g"
            % (len(jobs), len(scenarios), len(jobs) - len(todo), args.explore_sigma,
               args.collect_temperature))
    if todo:
        os.makedirs(run.path(PARTS), exist_ok=True)
    count = [len(jobs) - len(todo)]

    def one(job):
        # the meeting's own noise stream: the same whatever is played beside it
        rng = torch.Generator().manual_seed(
            runlog.episode_seed(args.seed, "noise", job["key"]))

        def noise(dim):
            return torch.randn(dim, generator=rng) * args.explore_sigma

        record, trace = episode.play(
            job["scenario"], steerer, config.meeting_config(args), planner=plan, which="clone",
            temperature=args.collect_temperature, noise=noise)
        steps = episode.transitions(record, trace, args.reward)
        np.savez(run.path(os.path.join(PARTS, part_name(job["key"]))), **columns(steps))
        record.update(arm="buffer", episode=job["k"], key=job["key"])
        return record

    def finished(job, record):
        store.add(record)
        count[0] += 1
        run.log("[buffer %d/%d] %s" % (count[0], len(jobs), evaluate.one_line(record)))

    evaluate.run_many(todo, one, localmodel.workers(args.workers, steerer), finished,
                      seed=args.seed)
    return [r for r in store.records if r["arm"] == "buffer"]


def columns(steps):
    """episode.transitions(...) -> the arrays of one meeting."""
    import numpy as np
    import torch
    seen, order = {}, []
    for e in steps:
        order.append(seen.get(e["speaker"], 0))
        seen[e["speaker"]] = order[-1] + 1
    return {"state": torch.stack([e["state"] for e in steps]).numpy(),
            "clone": torch.stack([e["clone"] for e in steps]).numpy(),
            "action": torch.stack([e["action"] for e in steps]).numpy(),
            "reward": np.array([e["r"] for e in steps], dtype=np.float32),
            "next": np.array([-1 if e["next"] is None else e["next"] for e in steps],
                             dtype=np.int64),
            "t": np.array([e["t"] for e in steps], dtype=np.int64),
            "order": np.array(order, dtype=np.int64)}


def join(parts, uids):
    """The meetings' arrays -> one buffer."""
    import numpy as np
    cols, offset = {}, 0
    for i, (part, uid) in enumerate(zip(parts, uids)):
        part = dict(part)
        n = len(part["reward"])
        part["next"] = np.where(part["next"] >= 0, part["next"] + offset, -1)
        part["episode"] = np.full(n, i, dtype=np.int64)
        part["uid"] = np.array([uid] * n)
        offset += n
        for k, v in part.items():
            cols.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in cols.items()}


def build_buffer(run, records):
    import numpy as np
    if os.path.exists(run.path(BUFFER)):
        return load_buffer(run.dir)
    parts = []
    for r in records:
        with np.load(run.path(os.path.join(PARTS, part_name(r["key"])))) as z:
            parts.append({k: z[k] for k in z.files})
    buf = join(parts, [r["uid"] for r in records])
    tmp = run.path("buffer_unfinished.npz")
    np.savez(tmp, **buf)
    os.replace(tmp, run.path(BUFFER))
    return buf


def load_buffer(folder):
    import numpy as np
    with np.load(os.path.join(folder, BUFFER)) as z:
        return {k: z[k] for k in z.files}


def describe_buffer(run, records, buf, args):
    import numpy as np
    score = [r["summary"]["checks_frac"] for r in records]
    uids = [r["uid"] for r in records]
    shift = np.linalg.norm(buf["action"] - buf["clone"], axis=1)
    out = {"episodes": len(records), "scenarios": len(set(uids)),
           "transitions": int(len(buf["reward"])),
           "steps_per_episode": len(buf["reward"]) / len(records),
           "reward": args.reward, "explore_sigma": args.explore_sigma,
           "pass_rate_mean": sum(score) / len(score), "pass_rate_sd": float(np.std(score)),
           # how much of the score is the scenario, and how much is left for the actions
           # (and for the luck of the other participants' sampling)
           "score_variance_between_scenarios": td3bc.variance_split(score, uids),
           "noise_length": float(shift.mean()),
           "clone_action_length": float(np.linalg.norm(buf["clone"], axis=1).mean()),
           "metrics": metrics.summarise(records),
           "info_metrics": info_metrics.summarise(records),
           "behaviour": evaluate.behaviour(records),
           "steering": steering.summary(records),
           "model_output_problems": evaluate.problems(records)}
    bins = [sum(min(9, int(x * 10 + 1e-9)) == i for x in score) for i in range(10)]
    runlog.plot_bars(run.path("buffer_rewards.png"), "Pass rate of the buffer's %d episodes"
                     % len(score), "episodes",
                     ["%.1f-%.1f" % (i / 10, (i + 1) / 10) for i in range(10)],
                     {"episodes": bins})
    run.log("buffer: %d transitions, pass rate %.3f (sd %.3f; share of the variance between "
            "scenarios %s), noise length %.2f" % (
                out["transitions"], out["pass_rate_mean"], out["pass_rate_sd"],
                out["score_variance_between_scenarios"], out["noise_length"]))
    return out


# ================================================================ TD3+BC
def critic_check(run, plan, buf, ret, args):
    """Would the critic predict meetings it has not seen? A run that is thrown away."""
    uids = sorted(set(buf["uid"].tolist()))
    if args.critic_check <= 0 or len(uids) < 3:
        return None
    random.Random(args.seed).shuffle(uids)
    held = set(uids[:max(1, round(args.critic_check * len(uids)))])
    inside = [i for i, u in enumerate(buf["uid"]) if u not in held]
    outside = [i for i, u in enumerate(buf["uid"]) if u in held]
    rows_out, ret_out = td3bc.subset(buf, outside), [ret[i] for i in outside]
    trial = td3bc.TD3BC(plan, td3bc.subset(buf, inside), args)
    curve = [dict(trial.evaluate(rows_out, ret_out), step=0)]
    for i in range(1, args.rl_steps + 1):
        trial.step()
        if i % args.save_every == 0 or i == args.rl_steps:
            curve.append(dict(trial.evaluate(rows_out, ret_out), step=i))
    plan.reset_head(args.seed)
    steps = [c["step"] for c in curve]
    runlog.plot_lines(run.path("critic_check.png"), "Does the critic predict unseen "
                      "scenarios?", "critic step", "correlation with what was earned",
                      {"over all steps": (steps, [c["correlation"] or 0 for c in curve]),
                       "within a scenario": (steps, [c["correlation_within_scenario"] or 0
                                                     for c in curve])})
    run.log("critic check (%d unseen scenarios): correlation %s, within a scenario %s"
            % (len(held), curve[-1]["correlation"], curve[-1]["correlation_within_scenario"]))
    return {"held_out_scenarios": len(held), "curve": curve, "final": curve[-1]}


def train(run, plan, buf, args):
    ret = td3bc.returns(buf["reward"], buf["next"], args.gamma)
    out = {"critic_check": critic_check(run, plan, buf, ret, args)}
    agent = td3bc.TD3BC(plan, buf, args)
    log, evals, saved = [], [dict(agent.evaluate(buf, ret), step=0)], []
    for i in range(1, args.rl_steps + 1):
        log.append(agent.step())
        if log[-1]["critic_loss"] != log[-1]["critic_loss"]:
            raise SystemExit("the critic loss is NaN at step %d" % i)
        if i % args.save_every == 0 or i == args.rl_steps:
            evals.append(dict(agent.evaluate(buf, ret), step=i))
            name = "rl_step%d" % i
            plan.save_head(run.path(os.path.join("checkpoints", name)))
            saved.append({"name": name, "step": i,
                          "policy_shift_norm": evals[-1]["policy_shift_norm"]})
            run.log("  step %d/%d  critic loss %.4f  Q %.3f  the RL moved the action by %.3f"
                    % (i, args.rl_steps, log[-1]["critic_loss"], log[-1]["q_mean"],
                       evals[-1]["policy_shift_norm"]))
    run.save_json("rl_train_log.json", log)
    run.save_json("rl_eval_log.json", evals)
    steps = [x["step"] for x in log]
    act = [x for x in log if "actor_loss" in x]
    loss = {"critic (MSE)": (steps, runlog.moving_average([x["critic_loss"] for x in log], 10))}
    q = {"Q of the buffer's actions": (steps, [x["q_mean"] for x in log]),
         "target": (steps, [x["target_mean"] for x in log])}
    if act:
        loss["BC term (MSE)"] = ([x["step"] for x in act], [x["bc_loss"] for x in act])
        q["Q of the planner's actions"] = ([x["step"] for x in act],
                                           [x["q_of_policy"] for x in act])
    runlog.plot_lines(run.path("rl_loss.png"), "TD3+BC losses", "critic step", "loss", loss)
    runlog.plot_lines(run.path("q_values.png"), "Q values (batch means)", "critic step", "Q", q)
    runlog.plot_lines(run.path("action_shift.png"), "How far the RL moved the action from "
                      "the clone", "critic step", "distance (mean over the buffer)",
                      {"RL head": ([e["step"] for e in evals],
                                   [e["policy_shift_norm"] for e in evals])})
    out["rl"] = {"critic_steps": args.rl_steps, "actor_steps": len(act), "alpha": args.alpha,
                 "first_critic_loss": log[0]["critic_loss"],
                 "last_critic_loss": log[-1]["critic_loss"],
                 "on_the_buffer": evals[-1], "checkpoints": saved}
    return out


def warnings(results, args):
    out = []
    b = results["buffer"]
    settled = b["metrics"]["total"]["settled"]
    if settled is not None and settled < 0.9:
        out.append("only %.0f%% of the buffer's meetings settled: the noise may be breaking "
                   "the settlement JSON (--plain_settlement in step 1 leaves it alone)"
                   % (100 * settled))
    v = b["score_variance_between_scenarios"]
    if v is not None and v > 0.8 and b["episodes"] > b["scenarios"]:
        out.append("%.0f%% of the variance of the score is between scenarios: the actions "
                   "explain little of it" % (100 * v))
    chk = results.get("critic_check")
    if chk:
        c = chk["final"]["correlation_within_scenario"]
        if c is None or c < 0.05:
            out.append("on unseen scenarios the critic does not tell a good action from a bad "
                       "one within a scenario (correlation %s): where the RL moves the action "
                       "is then arbitrary" % c)
    if "rl" in results:
        shift = results["rl"]["on_the_buffer"]["policy_shift_norm"]
        if shift < 0.1 * b["noise_length"]:
            out.append("the RL moved the action by %.3f, against %.2f of exploration noise: "
                       "DAT is nearly the self-clone" % (shift, b["noise_length"]))
        elif shift > b["noise_length"]:
            out.append("the last checkpoint moved the action by %.2f, further than the buffer "
                       "explored (%.2f): its Q values are extrapolated. Earlier checkpoints "
                       "are in step 3" % (shift, b["noise_length"]))
    if args.llm in ("mock", "tiny"):
        out.append("--llm %s is a test model: the numbers mean nothing" % args.llm)
    return out


if __name__ == "__main__":
    main()
