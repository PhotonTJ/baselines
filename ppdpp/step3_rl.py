"""STEP 3 of 4 - train the planner by reinforcement learning (REINFORCE, PPDPP's critic reward).

    python ppdpp/step3_rl.py --llm Qwen/Qwen3-8B --episodes 1000 --lr 1e-6 --gamma 0.999 --critic_samples 10 --critic_temperature 1.1 --return_norm running --eval_every 100 --seed 1

Starts from the step-2 planner. Each episode is one meeting on a TRAIN scenario: the
planner samples an act at every free chair turn, the critic scores the outcome, and the
planner takes one gradient step. Every --eval_every episodes (and once before training)
the planner is run greedily on the VALID scenarios; the checkpoint that does best there is
the one step 4 evaluates. The verifier's scores are logged throughout but never enter the
reward.

Reads  runs/step2_sft/<latest>/planner        (or --sft_run <run name>)
Writes runs/step3_rl/<run_name>/:
    planner_best/             best checkpoint on valid (used by step 4)
    planner_last/             the most recent checkpoint (used to resume)
    train_log.json            one row per training episode: acts, probabilities, rewards,
                              returns, loss, and the verifier's score
    conversations.json        every training meeting, turn by turn
    valid_conversations.json  every validation meeting of every evaluation
    results.json              the validation curve, the chosen checkpoint, act usage over
                              training, diagnostics and warnings
    loss.png, reward.png, pass_rate.png, acts.png
"""
import collections
import math
import os
import random

import config
from common import data, llm as llm_mod, localmodel, metrics, runlog
from ppdpp import episode, planner as planner_mod, prompts


def evaluate(planner, scenarios, llm, args, mcfg, store, tag, run):
    """Greedy run over `scenarios`. -> (summary dict, records)"""
    have = {r["key"]: r for r in store.records}

    def key_of(scenario):
        return "%s/%s" % (tag, scenario["uid"])

    def one(scenario):
        record = episode.run_episode(
            scenario, llm, args, mcfg,
            choose_act=lambda view: planner.select(view, greedy=True))
        record["key"], record["eval_tag"] = key_of(scenario), tag
        return record

    def finished(scenario, record):
        store.add(record)
        have[record["key"]] = record

    # the same seed at every evaluation: differences come from the planner
    localmodel.run_jobs(
        [s for s in scenarios if key_of(s) not in have], one,
        localmodel.workers(args.workers, llm), finished,
        lambda s: runlog.set_seed(runlog.episode_seed(args.seed, "valid", s["uid"])))
    records = [have[key_of(s)] for s in scenarios]
    summary = metrics.summarise(records)["total"]
    finals = [r["ppdpp"]["final_critic_reward"] for r in records
              if r["ppdpp"]["final_critic_reward"] is not None]
    summary["critic_reward"] = round(sum(finals) / len(finals), 4) if finals else None
    acts = collections.Counter(a for r in records for a in r["ppdpp"]["acts"])
    summary["acts"] = dict(acts)
    return summary, records


def main():
    ap = config.parser(__doc__.split("\n\n")[0], planner=True, critic=True)
    g = ap.add_argument_group("step 3 (PPDPP's RL settings)")
    g.add_argument("--sft_run", default="latest", help="a step-2 run name, or 'latest'")
    g.add_argument("--episodes", type=int, default=1000,
                   help="PPDPP: 10 rounds of 100 sampled dialogues = 1000")
    g.add_argument("--lr", type=float, default=1e-6, help="PPDPP: 1e-6")
    g.add_argument("--gamma", type=float, default=0.999, help="PPDPP: 0.999")
    g.add_argument("--return_norm", default="running",
                   choices=["running", "episode", "none"],
                   help="'episode' is upstream PPDPP and is degenerate here (see "
                        "planner.py); 'running' standardises against recent meetings")
    g.add_argument("--eval_every", type=int, default=100,
                   help="PPDPP evaluates after every round of 100")
    g.add_argument("--select_by", default="critic_reward",
                   choices=["critic_reward", "pass_rate"],
                   help="what picks the best checkpoint on valid. critic_reward keeps "
                        "the dataset's checks out of training entirely.")
    args = ap.parse_args()

    sft_dir = runlog.find_run(config.HERE, "step2_sft", args.sft_run)
    cfg = config.as_dict(args)
    cfg["sft_run_used"] = os.path.basename(sft_dir)
    run = runlog.Run(config.HERE, "step3_rl", args.run_name, cfg)
    mcfg = config.meeting_config(args)
    acts = prompts.ACT_NAMES

    train = data.load("train")
    valid = data.load("valid")
    if args.limit:
        train, valid = train[:args.limit], valid[:args.limit]

    llm = llm_mod.make_llm(args.llm, args.llm_dtype, args.llm_device_map,
                           reserve=14)       # GB: the planner trains beside it
    planner = planner_mod.make_planner(args, acts)
    normaliser = planner_mod.ReturnNormaliser(args.return_norm)
    store = runlog.Conversations(run)
    valid_store = runlog.Conversations(run, "valid_conversations")

    state = {"episodes_done": 0, "evals": [], "best": None, "train_log": [],
             "normaliser": []}
    if run.resumed and os.path.exists(run.path("state.json")):
        state = run.load_json("state.json")
        planner.load(run.path("planner_last"))
        normaliser.load(state["normaliser"])
        done = state["episodes_done"]
        store.keep(lambda r: r["episode"] <= done)
        valid_store.keep(lambda r: int(r["eval_tag"][2:]) <= done)
        run.log("resumed at episode %d (the optimiser's moment estimates restart)" % done)
    else:
        planner.load(os.path.join(sft_dir, "planner"))
    planner.start_rl(args.lr)
    run.log("step 3: %d episodes on %d train scenarios, valid %d, planner from %s"
            % (args.episodes, len(train), len(valid), sft_dir))

    def checkpoint(at):
        tag = "ep%d" % at
        if not any(e["episode"] == at for e in state["evals"]):
            summary, _ = evaluate(planner, valid, llm, args, mcfg, valid_store, tag, run)
            summary["episode"] = at
            state["evals"].append(summary)
            # a score of None (nothing settled, so nothing judged) ranks below any number.
            # Strictly greater: on a tie the earlier checkpoint is kept.
            def rank(e):
                return -math.inf if e[args.select_by] is None else e[args.select_by]
            if state["best"] is None or rank(summary) > rank(state["best"]):
                state["best"] = summary
                planner.save(run.path("planner_best"))
            run.log("  valid @ episode %d: critic reward %s  pass rate %.3f  solved %.3f  "
                    "acts %s%s" % (at, summary["critic_reward"], summary["pass_rate"],
                                   summary["solved"], summary["acts"],
                                   "   <- best, saved" if state["best"] is summary else ""))
        state["episodes_done"] = at
        state["normaliser"] = normaliser.state()
        planner.save(run.path("planner_last"))
        run.save_json("state.json", state)

    if state["episodes_done"] == 0 and not state["evals"]:
        checkpoint(0)                       # the warm-started planner, before any RL

    for ep in range(state["episodes_done"] + 1, args.episodes + 1):
        # a fresh shuffle of the train scenarios for every pass through them
        pass_no, pos = divmod(ep - 1, len(train))
        order = list(range(len(train)))
        random.Random(runlog.episode_seed(args.seed, "order", pass_no)).shuffle(order)
        scenario = train[order[pos]]

        runlog.set_seed(runlog.episode_seed(args.seed, "rl", ep))
        record = episode.run_episode(scenario, llm, args, mcfg,
                                     choose_act=lambda view: planner.select(view))
        rewards = record["ppdpp"]["rewards"]
        returns = planner_mod.discounted_returns(rewards, args.gamma)
        normalised = normaliser(returns)
        loss = planner.update(normalised)
        record["key"], record["episode"] = "ep%d" % ep, ep
        record["ppdpp"].update(returns=returns, normalised_returns=normalised, loss=loss)
        store.add(record)

        s = record["summary"]
        state["train_log"].append({
            "episode": ep, "uid": scenario["uid"], "turn_cap": s["turn_cap"],
            "num_agents": scenario["num_agents"],
            "acts": record["ppdpp"]["acts"],
            "probs": [[round(p, 4) for p in st["probs"]] for st in record["ppdpp"]["steps"]],
            "rewards": rewards, "returns": [round(x, 4) for x in returns],
            "normalised_returns": [round(x, 4) for x in normalised],
            "loss": loss, "episode_reward": record["ppdpp"]["episode_reward"],
            "final_critic_reward": record["ppdpp"]["final_critic_reward"],
            "pass_rate": s["checks_frac"], "solved": s["success"], "settled": s["settled"],
            "turns": s["turns_used"], "required_revealed": s["required_revealed"],
            "required_reveals": s["required_reveals"]})
        run.log("[%d/%d] %s  acts %s  rewards %s  loss %s  pass %.2f"
                % (ep, args.episodes, scenario["uid"], record["ppdpp"]["acts"],
                   [round(r, 2) for r in rewards],
                   "-" if loss is None else "%.4f" % loss, s["checks_frac"]))
        if ep % args.eval_every == 0 or ep == args.episodes:
            checkpoint(ep)

    # ------------------------------------------------------------ results and plots
    log = state["train_log"]
    window = max(1, min(100, len(log)))
    xs = [r["episode"] for r in log]
    losses = [r["loss"] or 0.0 for r in log]
    ep_rewards = [r["episode_reward"] or 0.0 for r in log]
    eval_x = [e["episode"] for e in state["evals"]]

    blocks = []
    for start in range(0, len(log), window):
        chunk = log[start:start + window]
        counts = collections.Counter(a for r in chunk for a in r["acts"])
        total = sum(counts.values()) or 1
        share = {a: round(counts[a] / total, 4) for a in acts}
        entropy = -sum(p * math.log2(p) for p in share.values() if p > 0)
        blocks.append({"episodes": "%d-%d" % (chunk[0]["episode"], chunk[-1]["episode"]),
                       "act_share": share, "act_entropy_bits": round(entropy, 4),
                       "mean_episode_reward": round(sum(r["episode_reward"] or 0
                                                        for r in chunk) / len(chunk), 4),
                       "mean_pass_rate": round(sum(r["pass_rate"] for r in chunk)
                                               / len(chunk), 4)})

    by_first_act = collections.defaultdict(list)
    for r in log:
        if r["acts"]:
            by_first_act[r["acts"][0]].append(r)
    first_act = {a: {"n": len(v),
                     "mean_return": round(sum(x["returns"][0] for x in v) / len(v), 4),
                     "mean_pass_rate": round(sum(x["pass_rate"] for x in v) / len(v), 4)}
                 for a, v in by_first_act.items()}

    judged = [st["critic"] for rec in store.records for st in rec["ppdpp"]["steps"]
              if st["critic"]["kind"] == "judged"]
    verdicts = collections.Counter(v for c in judged for v in c["verdicts"])
    n_verdicts = sum(verdicts.values()) or 1
    one_step = sum(len(r["acts"]) == 1 for r in log) / max(1, len(log))

    warnings = []
    if blocks and blocks[-1]["act_entropy_bits"] < 0.2:
        warnings.append("in the last %d episodes the planner used almost one act only "
                        "(%s): the policy has collapsed" % (window, blocks[-1]["act_share"]))
    if verdicts["unreadable"] / n_verdicts > 0.1:
        warnings.append("%.0f%% of the critic's replies were none of the allowed "
                        "sentences" % (100.0 * verdicts["unreadable"] / n_verdicts))
    decided_first = first_act.get(prompts.SETTLING_ACT, {"n": 0})["n"] / max(1, len(log))
    if len(log) >= window and sum(r["acts"][:1] == [prompts.SETTLING_ACT]
                                  for r in log[-window:]) / window > 0.5:
        warnings.append("in the last %d episodes the planner settled on the chair's very "
                        "first turn more than half the time, before anyone else spoke"
                        % window)
    best, first = state["best"], state["evals"][0]
    if best and best["episode"] == 0:
        warnings.append("no RL checkpoint beat the warm-started planner on valid; step 4 "
                        "will evaluate the warm-started planner")

    results = {
        "episodes": len(log), "select_by": args.select_by,
        "best_checkpoint": best, "before_rl": first, "valid_curve": state["evals"],
        "training_blocks": blocks,
        "share_of_episodes_with_one_planner_decision": round(one_step, 4),
        "share_of_episodes_settled_on_first_turn": round(decided_first, 4),
        "by_first_act": first_act,
        "critic_verdicts": dict(verdicts),
        "warnings": warnings,
    }
    run.save_json("train_log.json", log)
    store.finalise()
    valid_store.finalise()
    runlog.plot_lines(run.path("loss.png"), "REINFORCE loss", "episode", "loss",
                      {"per episode": (xs, losses),
                       "moving average (%d)" % window:
                           (xs, runlog.moving_average(losses, window))})
    runlog.plot_lines(run.path("reward.png"), "Critic reward", "episode", "reward", {
        "train, episode reward (moving average %d)" % window:
            (xs, runlog.moving_average(ep_rewards, window)),
        "valid, final critic reward (greedy)":
            (eval_x, [e["critic_reward"] or 0.0 for e in state["evals"]])})
    runlog.plot_lines(run.path("pass_rate.png"), "Verifier pass rate (not the reward)",
                      "episode", "pass rate", {
        "train (moving average %d)" % window:
            (xs, runlog.moving_average([r["pass_rate"] for r in log], window)),
        "valid (greedy)": (eval_x, [e["pass_rate"] for e in state["evals"]])})
    runlog.plot_lines(run.path("acts.png"), "Acts chosen during training",
                      "block of %d episodes" % window, "share of planner decisions",
                      {a: (list(range(1, len(blocks) + 1)),
                           [b["act_share"][a] for b in blocks]) for a in acts})
    run.save_json("results.json", results)
    if os.path.exists(run.path("state.json")):
        os.remove(run.path("state.json"))

    run.log("\nbefore RL  (valid): critic reward %s  pass rate %.3f  solved %.3f"
            % (first["critic_reward"], first["pass_rate"], first["solved"]))
    run.log("best       (valid): critic reward %s  pass rate %.3f  solved %.3f  at episode %d"
            % (best["critic_reward"], best["pass_rate"], best["solved"], best["episode"]))
    for w in warnings:
        run.log("WARNING: " + w)
    run.log("\nstep 3 done -> %s" % run.dir)
    run.log("next: python ppdpp/step4_evaluate.py")


if __name__ == "__main__":
    main()
