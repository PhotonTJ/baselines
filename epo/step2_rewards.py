"""STEP 2 of 4 - the process reward model judges every collected meeting, and each strategy
gets its training weight.

    python step2_rewards.py --prm Qwen/Qwen3-8B --prm_temperature 0.7 --gamma 0.99 --judge_reward score --advantage_baseline scenario --advantage_norm dataset --seed 1

For each meeting of step 1 the judge (PRM) reads the whole meeting, the strategies and the
meeting's score, and names the strategies that were critical. Then:

    reward    the meeting's score (0..1) for each strategy the judge named, and for the
              last strategy; 0 otherwise                       (--judge_reward score)
    return    R_t = r_t + gamma * R_{t+1}
    baseline  the mean return of the same scenario's rollouts at the same strategy
              position                                         (--advantage_baseline scenario)
    weight    A_t = (R_t - baseline) / largest |R - baseline| of the whole set
                                                               (--advantage_norm dataset)

A weight can be negative: the strategies of a rollout that did worse than the other
rollouts of its scenario are made less likely.

The authors' own rule is  --judge_reward one --advantage_baseline none --advantage_norm
trajectory  (a named strategy earns 1 whatever the meeting's score, no baseline, weights
normalised inside each meeting). results.json reports both, side by side.

The score is the share of the dataset's checks the meeting passed. These are TRAIN
scenarios; the test scenarios are never judged or trained on.

Writes runs/step2_rewards/<run_name>/:
    rl_data.json          the training set: per meeting, the strategist's conversation in
                          the authors' format, with rewards, returns, baselines and weights
    prm_verdicts.json     the judge's raw reply for every meeting, and how it was read
    conversations.json    the judged meetings again, each with its verdict and weights
                          next to the turns (for reading; step 3 uses rl_data.json)
    results.json          how often the judge named which strategy, the weights, and how
                          the weights relate to the meetings' scores, for this run's rule
                          and for the authors'
    advantages.png, critical_by_turn.png, weight_by_score.png
"""
import collections
import json
import os

import config
import data
import episode
import llm as llm_mod
import localmodel
import prompts
import rewards
import runlog

BINS = [("0", lambda x: x <= 0), ("0-0.25", lambda x: 0 < x <= 0.25),
        ("0.25-0.5", lambda x: 0.25 < x <= 0.5), ("0.5-0.75", lambda x: 0.5 < x <= 0.75),
        ("0.75-1", lambda x: x > 0.75)]


def _pearson(xs, ys):
    n = len(xs)
    if n < 2:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sx = sum((x - mx) ** 2 for x in xs) ** 0.5
    sy = sum((y - my) ** 2 for y in ys) ** 0.5
    if not sx or not sy:
        return None
    return round(sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy), 4)


def main():
    ap = config.parser(__doc__.split("\n\n")[0], llm=False, strategist=False)
    g = ap.add_argument_group("step 2")
    g.add_argument("--collect_run", default="latest", help="a step-1 run name, or 'latest'")
    g.add_argument("--prm", default="Qwen/Qwen3-8B",
                   help="the judge. chosen: the shared local model (the paper uses "
                        "GPT-4o), or another one, e.g. Qwen/Qwen3.5-9B. 'mock' for tests.")
    g.add_argument("--prm_dtype", default="bfloat16")
    g.add_argument("--prm_device_map", default="one")
    g.add_argument("--prm_temperature", type=float, default=0.7, help="authors' code: 0.7")
    g.add_argument("--prm_max_tokens", type=int, default=256,
                   help="room for the indexes and a short reasoning")
    g.add_argument("--gamma", type=float, default=0.99, help="paper: 0.99")
    g.add_argument("--judge_reward", default="score", choices=list(rewards.JUDGE_REWARDS),
                   help="what a strategy named by the judge earns. chosen: score (the "
                        "meeting's score, so a failed meeting rewards nothing). 'one' is "
                        "the authors' rule: 1, whatever the meeting scored.")
    g.add_argument("--advantage_baseline", default="scenario",
                   choices=list(rewards.BASELINES),
                   help="what is subtracted from a return. chosen: scenario (the mean of "
                        "the same scenario's rollouts; needs --rollouts >= 2 in step 1). "
                        "'dataset' = the mean over all meetings. 'none' is the authors' "
                        "rule: weights are then never negative.")
    g.add_argument("--advantage_norm", default="dataset", choices=list(rewards.NORMS),
                   help="chosen: dataset (divide by the largest value of the whole set). "
                        "'trajectory' is the authors' rule: the largest of the same "
                        "meeting.")
    g.add_argument("--workers", type=int, default=0,
                   help="judge calls played at once. 0 = 128 with vLLM, 32 with transformers "
                        "(their replies are generated in batches; GEN_BATCH sets the "
                        "largest, default 32) and 1 otherwise. Does not change the seeds.")
    args = ap.parse_args()

    cfg = config.as_dict(args)
    collect_dir = runlog.find_run(config.HERE, config.STEP1, args.collect_run)
    cfg["collect_dir"] = collect_dir
    run = runlog.Run(config.HERE, config.STEP2, args.run_name, cfg)
    with open(os.path.join(collect_dir, "results.json"), encoding="utf-8") as f:
        collected = json.load(f)
    with open(os.path.join(collect_dir, "conversations.json"), encoding="utf-8") as f:
        records = json.load(f)
    if args.limit:
        records = records[:args.limit]
    records = [r for r in records if r["epo"]["steps"]]
    by_uid = {s["uid"]: s for s in data.load_all()}

    per_scenario = collections.Counter(r["uid"] for r in records)
    alone = sum(1 for r in records if per_scenario[r["uid"]] < 2)
    if args.advantage_baseline == "scenario" and alone == len(records):
        raise SystemExit("--advantage_baseline scenario compares the rollouts of one "
                         "scenario with each other, but %s has one meeting per scenario. "
                         "Collect with --rollouts 2 or more, or use --advantage_baseline "
                         "dataset." % collect_dir)

    prm = llm_mod.make_llm(args.prm, args.prm_dtype, args.prm_device_map)
    store = runlog.Conversations(run, "prm_verdicts")
    done = store.keys()
    todo = [{"key": r["key"], "record": r} for r in records if r["key"] not in done]
    run.log("step 2: %d meetings from %s (round %s), %d already judged, judge: %s"
            % (len(records), collect_dir, collected.get("round"), len(records) - len(todo),
               args.prm))
    count = [len(records) - len(todo)]

    def one(job):
        r = job["record"]
        messages = prompts.prm_messages(by_uid[r["uid"]], r["epo"]["messages"],
                                        r["epo"]["closing_turns"],
                                        round(10 * r["epo"]["score"], 1))
        return prm.chat(messages, max_tokens=args.prm_max_tokens,
                        temperature=args.prm_temperature, top_p=1.0, top_k=0, n=1)[0]

    def finished(job, reply):
        r = job["record"]
        n = len(r["epo"]["steps"])
        critical, parsed, dropped = rewards.parse_indexes(reply, n)
        store.add({"key": r["key"], "uid": r["uid"], "score": r["epo"]["score"],
                   "strategies": [st["strategy"] for st in r["epo"]["steps"]],
                   "reply": reply, "parsed": parsed, "critical": critical,
                   "indexes_ignored": dropped})
        count[0] += 1
        run.log("[%d/%d] %s  score %.2f  critical %s of %d%s"
                % (count[0], len(records), r["key"], r["epo"]["score"], critical, n,
                   "" if parsed else "  (reply not readable: no strategy named)"))

    workers = localmodel.workers(args.workers, prm)
    episode.run_many(todo, one, workers, finished, seed=(args.seed, "prm"))

    # ---------------------------------------------------------------- weights
    verdicts = {v["key"]: v for v in store.records}
    scores = [r["epo"]["score"] for r in records]
    criticals = [verdicts[r["key"]]["critical"] for r in records]
    lengths = [len(r["epo"]["steps"]) for r in records]
    groups = [r["uid"] for r in records]
    mine = {"judge_reward": args.judge_reward, "baseline": args.advantage_baseline,
            "norm": args.advantage_norm}
    rw, rets, base, adv_all = rewards.weights(scores, criticals, lengths, groups,
                                              args.gamma, **mine)
    authors = rewards.weights(scores, criticals, lengths, groups, args.gamma,
                              **rewards.AUTHORS)[3]

    rl_data, judged, unusable = [], [], 0
    for i, r in enumerate(records):
        adv = list(adv_all[i])
        for j, st in enumerate(r["epo"]["steps"]):
            if not st["strategy"]:              # the strategist gave none: nothing to learn
                adv[j] = 0.0
                unusable += 1
        adv_all[i] = adv
        conv, k = [], 0
        for msg in r["epo"]["messages"]:
            if msg["role"] == "assistant":
                conv.append({"from": "gpt", "value": msg["content"], "score": str(adv[k]),
                             "index": k + 1, "turn_kind": r["epo"]["steps"][k]["kind"]})
                k += 1
            else:
                conv.append({"from": "system" if msg["role"] == "system" else "human",
                             "value": msg["content"]})
        credit = {"score": r["epo"]["score"], "critical": criticals[i],
                  "rewards": rw[i], "returns": rets[i], "baselines": base[i],
                  "advantages": adv, "advantages_authors_rule": authors[i]}
        rl_data.append(dict({"key": r["key"], "uid": r["uid"], "domain": r["domain"]},
                            conversations=conv, **credit))
        # the meeting itself, with the judge's verdict and the weights next to its turns
        r["epo"]["judge"] = dict(credit, reply=verdicts[r["key"]]["reply"],
                                 reply_readable=verdicts[r["key"]]["parsed"])
        for st, a, c in zip(r["epo"]["steps"], adv, range(1, len(adv) + 1)):
            st["weight"], st["named_critical"] = a, c in criticals[i]
        judged.append(r)
    run.save_json("rl_data.json", rl_data)
    run.save_json("conversations.json", judged)

    # ---------------------------------------------------------------- what came out
    n_meet = max(1, len(records))
    n_strat = sum(lengths)
    named, slots = collections.Counter(), collections.Counter()
    kinds_named, kinds_all = collections.Counter(), collections.Counter()
    all_named = none_named = named_in_failed = 0
    for r, crit in zip(records, criticals):
        all_named += len(crit) == len(r["epo"]["steps"])
        none_named += not crit
        named_in_failed += bool(crit) and r["epo"]["score"] <= 0
        for st in r["epo"]["steps"]:
            slots[st["index"]] += 1
            kinds_all[st["kind"]] += 1
            if st["index"] in crit:
                named[st["index"]] += 1
                kinds_named[st["kind"]] += 1

    def by_score(weight_lists):
        """Mean total weight of a meeting, by the meeting's score."""
        totals = [sum(w) for w in weight_lists]
        out = {}
        for label, inside in BINS:
            got = [t for t, s in zip(totals, scores) if inside(s)]
            out[label] = round(sum(got) / len(got), 4) if got else None
        return {"mean_meeting_weight_by_score": out,
                "correlation_score_vs_meeting_weight": _pearson(scores, totals)}

    relation = {"this run": by_score(adv_all), "authors' rule": by_score(authors)}
    flat = [a for adv in adv_all for a in adv]
    edges = [-1.0 + 0.2 * b for b in range(10)]
    hist = collections.Counter(min(9, max(0, int((a + 1.0) / 0.2))) for a in flat)
    zero_meetings = sum(not any(adv) for adv in adv_all)
    parsed_ok = sum(v["parsed"] for v in verdicts.values()) / max(1, len(verdicts))

    warnings = []
    if parsed_ok < 0.9:
        warnings.append("the judge's reply could be read in only %.0f%% of the meetings; "
                        "in the others no strategy counts as critical" % (100 * parsed_ok))
    if all_named / n_meet > 0.8:
        warnings.append("the judge named EVERY strategy critical in %.0f%% of the meetings: "
                        "it is not separating good strategies from bad"
                        % (100 * all_named / n_meet))
    if none_named / n_meet > 0.8:
        warnings.append("the judge named NO strategy in %.0f%% of the meetings: the "
                        "weights then come from the meetings' scores alone"
                        % (100 * none_named / n_meet))
    if zero_meetings / n_meet > 0.5:
        warnings.append("%.0f%% of the meetings have zero weight on every strategy and "
                        "teach nothing" % (100 * zero_meetings / n_meet))
    if args.advantage_baseline == "scenario" and alone:
        warnings.append("%d meetings are the only rollout of their scenario: the scenario "
                        "baseline leaves them with zero weight" % alone)
    corr = relation["this run"]["correlation_score_vs_meeting_weight"]
    if corr is not None and corr < 0.2:
        warnings.append("a meeting's weight barely follows its score (correlation %.2f): "
                        "training will be close to imitating the collected strategies "
                        "whatever their outcome" % corr)

    results = {
        "round": collected.get("round"), "collect_dir": collect_dir, "prm": args.prm,
        "gamma": args.gamma, "rule": mine, "authors_rule": rewards.AUTHORS,
        "n_meetings": len(records), "n_strategies": n_strat,
        "judge_reply_readable": round(parsed_ok, 4),
        "indexes_ignored": sum(v["indexes_ignored"] for v in verdicts.values()),
        "critical_share_by_position": {str(k): round(named[k] / slots[k], 4)
                                       for k in sorted(slots)},
        "critical_share_by_turn_kind": {k: round(kinds_named[k] / kinds_all[k], 4)
                                        for k in sorted(kinds_all)},
        "meetings_with_every_strategy_named": round(all_named / n_meet, 4),
        "meetings_with_no_strategy_named": round(none_named / n_meet, 4),
        "failed_meetings_where_the_judge_named_a_strategy": round(
            named_in_failed / n_meet, 4),
        "meetings_with_zero_weight": round(zero_meetings / n_meet, 4),
        "meetings_alone_in_their_scenario": alone,
        "strategies_without_text": unusable,
        "mean_weight": round(sum(flat) / max(1, len(flat)), 4),
        "mean_absolute_weight": round(sum(abs(a) for a in flat) / max(1, len(flat)), 4),
        "share_of_weights_negative": round(sum(a < 0 for a in flat) / max(1, len(flat)), 4),
        "weight_histogram": {"%.1f to %.1f" % (e, e + 0.2): hist[b]
                             for b, e in enumerate(edges)},
        "weights_vs_score": relation,
        "warnings": warnings,
    }
    store.finalise()
    labels = ["%.1f" % e for e in edges]
    runlog.plot_bars(run.path("advantages.png"),
                     "Weights A_t on the strategies (bin starts; reward %s, baseline %s, "
                     "norm %s)" % (args.judge_reward, args.advantage_baseline,
                                   args.advantage_norm), "strategies", labels,
                     {"strategies": [hist[b] for b in range(10)]})
    positions = [str(k) for k in sorted(slots)]
    runlog.plot_bars(run.path("critical_by_turn.png"),
                     "Share of strategies the judge named critical, by position",
                     "share", positions,
                     {"named critical": [named[int(k)] / slots[int(k)] for k in positions]})
    bin_labels = [b[0] for b in BINS]
    runlog.plot_bars(run.path("weight_by_score.png"),
                     "Mean total weight of a meeting, by the meeting's score", "weight",
                     bin_labels,
                     {name: [relation[name]["mean_meeting_weight_by_score"][b]
                             for b in bin_labels] for name in relation})
    run.save_json("results.json", results)

    run.log("")
    for k in ("rule", "judge_reply_readable", "critical_share_by_position",
              "critical_share_by_turn_kind", "meetings_with_every_strategy_named",
              "meetings_with_no_strategy_named",
              "failed_meetings_where_the_judge_named_a_strategy",
              "meetings_with_zero_weight", "mean_weight", "mean_absolute_weight",
              "share_of_weights_negative"):
        run.log("%-50s %s" % (k, results[k]))
    for name in relation:
        run.log("%-50s %s" % ("weight by score (%s)" % name, relation[name]))
    for w in warnings:
        run.log("WARNING: " + w)
    run.log("\nstep 2 done -> %s" % run.dir)


if __name__ == "__main__":
    main()
