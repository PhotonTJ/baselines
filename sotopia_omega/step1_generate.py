"""STEP 1 of 4 - the expert plays the train scenarios with strategy injection; the meetings
that pass the filter become the training corpus.

    python step1_generate.py --corpus dsi --expert_llm Qwen/Qwen3.5-9B --who all --rate_from round1 --signal exact --nsi_calls 1 --nsi_max_tokens 384 --goal_c 7.5 --goal_c_high 8.5 --goal_p 8.5 --filter rating --rating_samples 3 --rating_max_tokens 512 --accept_with_nsi 8.0 --accept_without_nsi 8.5 --max_attempts 4 --keep passing --corpus_actions spoken --expert_temperature 1.0 --expert_top_p 0.95 --expert_top_k 0 --advisor_max_tokens 160 --chair_max_tokens 96 --settle_max_tokens 768 --split train --seed 1

--corpus dsi   (default) dynamic strategy injection: the method
--corpus raw   no injection, same loop and filter: the control row
--corpus nsi   the slow workflow at every eligible action
--corpus ssi   the one-sentence strategy at every eligible action

One run per corpus; the run is named after the corpus unless --run_name is given.
--dry_run prints how many model calls the run will make, and stops.

The expert is a local model, Qwen3.5-9B: no API call is made. It needs transformers 5.6 or
newer, or vLLM. Many scenarios are played at once and their replies generated in batches (--workers).

Writes runs/step1_generate/<run_name>/:
    corpus.jsonl            the training examples: plain prompt -> action
    conversations.json      EVERY attempt of every scenario, turn by turn: the strategy
                            each action was given and why, each hidden thinking reply,
                            the final rating's replies, whether it passed, whether it was
                            kept, and the verifier's result
    results.json            acceptance, attempts, the strategy mix, how the filter agrees
                            with the verifier, scores of all / kept meetings, corpus counts
    kept_meetings.json      the kept meetings only, one line each, for a quick look
    strategy_mix.png  attempts.png  filter_agreement.png  pass_by_strategy.png
    signal_at_decisions.png   (--corpus dsi only: the other corpora rate nothing)
    filter_vs_verifier.png    (--filter rating only)
    config.json  log.txt
"""
import collections
import os

import config
import corpus
import evaluate
import generate
import llm as llm_mod
import metrics
import runlog
import strategy


def estimate(scenarios, args, mode):
    """(fewest, most) model calls this run can make."""
    low = high = 0
    for s in scenarios:
        eligible, actions = strategy.eligible_actions(s, args)
        judge = 1 if args.filter == "rating" else 0
        extra = 0 if mode == "raw" else eligible * (
            (args.nsi_calls if mode in ("dsi", "nsi") else 0)
            + (1 if mode == "dsi" and args.signal == "rating" else 0))
        one_low, one_high = actions + judge, actions + judge + extra
        low += one_low * (args.max_attempts if args.keep == "passing" else 1)
        high += one_high * args.max_attempts
    return low, high


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def _corr(xs, ys):
    pairs = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    n = len(pairs)
    if n < 3:
        return None
    mx, my = sum(p[0] for p in pairs) / n, sum(p[1] for p in pairs) / n
    sxx = sum((p[0] - mx) ** 2 for p in pairs)
    syy = sum((p[1] - my) ** 2 for p in pairs)
    if not sxx or not syy:
        return None
    return round(sum((p[0] - mx) * (p[1] - my) for p in pairs) / (sxx * syy) ** 0.5, 4)


def main():
    ap = config.parser(__doc__.split("\n\n")[0], ["meeting", "expert", "method", "filter"],
                       sampling=False)
    g = ap.add_argument_group("step 1")
    g.add_argument("--corpus", default="dsi", choices=list(strategy.MODES))
    g.add_argument("--split", default="train", choices=config.SPLITS,
                   help="the scenarios the corpus is generated on. Never a test split.")
    g.add_argument("--dry_run", action="store_true",
                   help="print the number of model calls this run will make, and stop")
    args = config.parse(ap)
    mode = args.corpus
    if args.split.startswith("test") or args.split == "all":
        raise SystemExit("the corpus must not be generated on test scenarios")
    scenarios = evaluate.scenarios_for(args.split, args.limit)
    low, high = estimate(scenarios, args, mode)
    plan = ("%d scenarios, corpus '%s': between %d and %d model calls to %s"
            % (len(scenarios), mode, low, high, args.expert_llm))
    if args.dry_run:
        print(plan)
        return

    run = runlog.Run(config.HERE, config.STEP1, args.run_name or mode, config.as_dict(args))
    run.log(plan)
    expert = llm_mod.make_llm(args.expert_llm, args.llm_dtype, args.llm_device_map,
                              role="EXPERT")
    mcfg = config.meeting_config(args, expert=True)
    workers = config.workers(args, run, expert)
    by_uid = {s["uid"]: s for s in scenarios}

    store = runlog.Conversations(run)
    if not store.records and os.path.exists(run.path("conversations.json")):
        store.records = run.load_json("conversations.json")
    finished = {r["uid"] for r in store.records if r.get("last_attempt")}
    store.keep(lambda r: r["uid"] in finished)      # drop a scenario cut off mid-loop
    todo = [{"seed_key": s["uid"], "scenario": s} for s in scenarios
            if s["uid"] not in finished]
    run.log("%d scenarios to play (%d already done)" % (len(todo), len(finished)))
    count = [len(finished)]

    def one(job):
        return generate.attempts(job["scenario"], expert, mcfg, args, mode,
                                 seed=args.seed)

    def done(job, records):
        for r in records:
            r["key"] = "%s|%d" % (r["uid"], r["attempt"])
            store.add(r)
        count[0] += 1
        kept = [r for r in records if r["omega"]["kept"]]
        run.log("[%d/%d] %s  attempts %d  passed %d  kept %d (%s)  strategies %s  "
                "verifier pass of kept %.2f"
                % (count[0], len(scenarios), job["scenario"]["uid"], len(records),
                   sum(r["omega"]["passed"] for r in records), len(kept),
                   kept[0]["omega"]["kept_because"],
                   dict(sum((collections.Counter(r["omega"]["strategies"])
                             for r in records), collections.Counter())),
                   sum(r["summary"]["checks_frac"] for r in kept) / len(kept)))

    evaluate.run_many(todo, one, workers, done, seed=args.seed)
    records = store.finalise()

    # ---------------------------------------------------------------- the corpus
    kept = [r for r in records if r["omega"]["kept"]]
    items = [e for r in kept
             for e in corpus.examples(by_uid[r["uid"]], r, args.who, args.corpus_actions)]
    corpus.check(items)
    corpus.save(run.path("corpus.jsonl"), items)
    run.save_json("kept_meetings.json", [
        {"uid": r["uid"], "attempt": r["attempt"], "why": r["omega"]["kept_because"],
         "filter_score": r["omega"]["filter_score"], "nsi_used": r["omega"]["nsi_used"],
         "verifier_pass_rate": r["summary"]["checks_frac"],
         "solved": r["summary"]["success"], "settled": r["summary"]["settled"],
         "needed_facts_on_record": "%d/%d" % (r["summary"]["required_revealed"],
                                              r["summary"]["required_reveals"])}
        for r in kept])

    # ---------------------------------------------------------------- the numbers
    per_scenario = collections.defaultdict(list)
    for r in records:
        per_scenario[r["uid"]].append(r)
    n = len(per_scenario)
    turns = [t for r in records for t in r["transcript"]]
    decided = [t["omega"] for t in turns if (t.get("omega") or {}).get("eligible")]
    mix = collections.Counter(o["strategy"] for o in decided)
    rated = [o["rating"] for o in decided if "rating" in o]
    final = [r["omega"]["final_rating"] for r in records if r["omega"]["final_rating"]]
    passed = [r for r in records if r["omega"]["passed"]]
    failed = [r for r in records if not r["omega"]["passed"]]

    def cell(filter_pass, solved):
        return sum(1 for r in records if r["omega"]["passed"] == filter_pass
                   and bool(r["summary"]["success"]) == solved)

    def group(name, rs):
        return {"meetings": len(rs),
                "pass_rate": _mean(r["summary"]["checks_frac"] for r in rs),
                "solved": _mean(r["summary"]["success"] for r in rs),
                "needed_facts_on_record": _mean(
                    r["summary"]["required_revealed"] / r["summary"]["required_reveals"]
                    for r in rs if r["summary"]["required_reveals"])}

    by_strategy = {
        "NSI used": [r for r in records if r["omega"]["nsi_used"]],
        "SSI only": [r for r in records if not r["omega"]["nsi_used"]
                     and r["omega"]["strategies"].get("ssi")],
        "eligible, all plain": [r for r in records if r["omega"]["eligible_actions"]
                                and not r["omega"]["strategies"].get("nsi")
                                and not r["omega"]["strategies"].get("ssi")],
        "no eligible action": [r for r in records if not r["omega"]["eligible_actions"]],
    }
    results = {
        "step": config.STEP1, "corpus": mode, "name": strategy.NAMES[mode],
        "split": args.split, "expert_llm": args.expert_llm, "who": args.who,
        "n_scenarios": n, "attempts_played": len(records),
        "attempts_per_scenario": dict(sorted(collections.Counter(
            len(v) for v in per_scenario.values()).items())),
        "scenarios_with_a_passing_attempt": sum(
            any(r["omega"]["passed"] for r in v) for v in per_scenario.values()),
        "passed_by_attempt_number": {
            k: _mean(r["omega"]["passed"] for r in records if r["attempt"] == k)
            for k in range(1, args.max_attempts + 1)},
        "kept_meetings": len(kept),
        "kept_because": dict(collections.Counter(r["omega"]["kept_because"]
                                                 .split(",")[0].split(" of ")[0]
                                                 for r in kept)),
        "kept_per_scenario": dict(sorted(collections.Counter(
            sum(r["omega"]["kept"] for r in v) for v in per_scenario.values()).items())),
        "injection": {
            "eligible_actions": len(decided),
            "eligible_actions_per_meeting": round(len(decided) / max(1, len(records)), 3),
            "meetings_with_no_eligible_action": sum(
                not r["omega"]["eligible_actions"] for r in records),
            "strategy_mix": dict(mix),
            "meetings_that_switched_to_nsi": sum(r["omega"]["switched_to_nsi"]
                                                 for r in records),
            "nsi_gave_no_draft": sum(1 for o in decided if o.get("nsi_failed")),
            "signal": args.signal if mode == "dsi" else None,
            "mean_goal_c_at_decisions": _mean(x["goal_c"] for x in rated),
            "mean_goal_p_at_decisions": _mean(x["goal_p"] for x in rated),
            "ratings_unreadable": sum(1 for x in rated if x.get("unreadable")),
        },
        "filter": {
            "kind": args.filter,
            "bars": {"with NSI": args.accept_with_nsi, "without NSI": args.accept_without_nsi}
            if args.filter == "rating" else {"all checks": 1.0},
            "passed": len(passed), "failed": len(failed),
            "final_rating_mean_goal_c": _mean(x["goal_c"] for x in final),
            "final_rating_unreadable": sum(1 for x in final if x["unreadable"]),
            "final_rating_samples_unreadable": sum(
                1 for x in final for smp in x["samples"] if smp["goal_c"] is None),
        },
        "filter_agreement": {
            "what": "the filter's verdict against the scenario's own checks, over every "
                    "attempt (the checks are never shown to the expert)",
            "passed_and_solved": cell(True, True),
            "passed_not_solved": cell(True, False),
            "failed_but_solved": cell(False, True),
            "failed_not_solved": cell(False, False),
            "verifier_pass_rate_of_passed": _mean(r["summary"]["checks_frac"] for r in passed),
            "verifier_pass_rate_of_failed": _mean(r["summary"]["checks_frac"] for r in failed),
            "correlation_filter_score_with_pass_rate": _corr(
                [r["omega"]["filter_score"] for r in records],
                [r["summary"]["checks_frac"] for r in records]),
        },
        "by_strategy_used": {k: group(k, v) for k, v in by_strategy.items()},
        "all_attempts": metrics.summarise(records),
        "kept": metrics.summarise(kept),
        "kept_unsettled": sum(not r["summary"]["settled"] for r in kept),
        "corpus_examples": corpus.describe(items),
        "model_output_problems": evaluate.problems(records),
        "llm_calls": sum(r["summary"]["llm_calls"] for r in records),
        "extra_calls": sum(r["summary"]["aux_calls"] for r in records),
        "expert_usage": expert.usage() if hasattr(expert, "usage") else None,
    }
    warnings = []
    inj = results["injection"]
    if mode != "raw":
        share = inj["meetings_with_no_eligible_action"] / max(1, len(records))
        if share > 0.2:
            warnings.append("%.0f%% of the meetings had no action that could be injected "
                            "(--rate_from %s%s): in those the corpus is plain self-play"
                            % (100 * share, args.rate_from,
                               "" if args.inject_settlement else ", settlement never "
                                                                 "injected"))
        if mode == "dsi" and len(decided) >= 20 and max(mix.values()) / len(decided) > 0.95:
            warnings.append("the dynamic rule chose '%s' at %.0f%% of the eligible "
                            "actions: it is not selecting"
                            % (mix.most_common(1)[0][0],
                               100 * max(mix.values()) / len(decided)))
    if len(records) >= 20:
        rate = len(passed) / len(records)
        if rate > 0.95:
            warnings.append("%.0f%% of the attempts passed the filter: it filters almost "
                            "nothing" % (100 * rate))
        if rate < 0.05:
            warnings.append("only %.0f%% of the attempts passed the filter: the corpus is "
                            "mostly 'best of %d'" % (100 * rate, args.max_attempts))
    agree = results["filter_agreement"]
    if args.filter == "rating" and passed and failed and \
            agree["verifier_pass_rate_of_passed"] <= agree["verifier_pass_rate_of_failed"]:
        warnings.append("meetings the expert's rating accepted do NOT score higher on the "
                        "scenario's checks than those it rejected (%.3f vs %.3f): the "
                        "filter is not selecting better meetings"
                        % (agree["verifier_pass_rate_of_passed"],
                           agree["verifier_pass_rate_of_failed"]))
    if results["kept_unsettled"]:
        warnings.append("%d kept meetings have no readable settlement"
                        % results["kept_unsettled"])
    if final and results["filter"]["final_rating_unreadable"] / len(final) > 0.1:
        warnings.append("%.0f%% of the final ratings could not be read at all (scored 0); "
                        "raise --rating_max_tokens"
                        % (100 * results["filter"]["final_rating_unreadable"] / len(final)))
    results["warnings"] = warnings

    # ---------------------------------------------------------------- plots
    order = ["nsc", "ssi", "nsi"]
    runlog.plot_bars(run.path("strategy_mix.png"),
                     "Strategy given at the eligible actions (%s)" % mode, "actions",
                     order, {"actions": [mix.get(k, 0) for k in order]})
    bins = list(range(0, 11))
    if rated:
        runlog.plot_bars(run.path("signal_at_decisions.png"),
                         "The signal at each decision (%s)" % args.signal, "decisions",
                         [str(b) for b in bins],
                         {"goal_c": [sum(1 for x in rated if int(round(x["goal_c"])) == b)
                                     for b in bins],
                          "goal_p": [sum(1 for x in rated if int(round(x["goal_p"])) == b)
                                     for b in bins]})
    ks = list(range(1, args.max_attempts + 1))
    runlog.plot_bars(run.path("attempts.png"), "The regeneration loop", "share / count",
                     ["attempt %d" % k for k in ks],
                     {"share that passed the filter":
                      [results["passed_by_attempt_number"][k] for k in ks],
                      "share kept": [_mean(r["omega"]["kept"] for r in records
                                           if r["attempt"] == k) for k in ks]})
    if args.filter == "rating" and final:
        scores = [int(round(r["omega"]["filter_score"])) for r in records]
        runlog.plot_lines(run.path("filter_vs_verifier.png"),
                          "Does the expert's final rating track the checks?",
                          "final goal_c (rounded)", "mean share of checks passed",
                          {"all attempts": (
                              [b for b in bins if b in scores],
                              [_mean(r["summary"]["checks_frac"]
                                     for r, sc in zip(records, scores) if sc == b)
                               for b in bins if b in scores])})
    runlog.plot_matrix(run.path("filter_agreement.png"), "Filter against the checks",
                       ["not solved", "solved"],
                       [[agree["failed_not_solved"], agree["failed_but_solved"]],
                        [agree["passed_not_solved"], agree["passed_and_solved"]]],
                       xlabel="the scenario's checks", ylabel="filter: failed / passed")
    names = [k for k, v in by_strategy.items() if v]
    runlog.plot_bars(run.path("pass_by_strategy.png"),
                     "Checks passed, by what the meeting was given", "score", names,
                     {"pass rate": [results["by_strategy_used"][k]["pass_rate"] for k in names],
                      "solved": [results["by_strategy_used"][k]["solved"] for k in names]})
    run.save_json("results.json", results)

    run.log("")
    run.log(metrics.format_table(results["all_attempts"], "all attempts"))
    run.log(metrics.format_table(results["kept"], "kept meetings"))
    for key in ("attempts_per_scenario", "kept_because", "kept_per_scenario", "injection",
                "filter", "filter_agreement", "by_strategy_used", "corpus_examples",
                "expert_usage"):
        run.log("%s: %s" % (key, results[key]))
    for w in warnings:
        run.log("WARNING: " + w)
    run.log("\n%s done -> %s" % (config.STEP1, run.dir))


if __name__ == "__main__":
    main()
