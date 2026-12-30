"""STEP 1 of 4 - build the act-labelled chair turns the planner is warm-started on.

    python ppdpp/step1_make_sft_data.py --llm Qwen/Qwen3-8B --seed 1

PPDPP warm-starts its planner on dialogues whose system turns carry a human-annotated
strategy label. No such corpus exists for these meetings, so it is made here, in two moves:

  1. run every TRAIN and VALID scenario once with the chair given no act at all (the
     language model chairs as it sees fit),
  2. label each chair turn with one of the four acts. A turn that recorded the settlement
     is `decide` by definition; the others are labelled by the annotator model.

Test scenarios are never touched. Each labelled turn is stored with the planner's view of
the meeting just before it, which is exactly what the planner will be asked to classify.

Writes runs/step1_sft_data/<run_name>/:
    sft_data.json        the labelled turns (train and valid)
    conversations.json   every meeting, turn by turn
    results.json         label counts, annotator failures, and how the no-planner chair
                         scored on train/valid (the untrained reference point)
    label_distribution.png
"""
import collections

import config
from common import data, llm as llm_mod, localmodel, metrics, runlog
from ppdpp import episode, prompts


def main():
    ap = config.parser(__doc__.split("\n\n")[0])
    g = ap.add_argument_group("step 1")
    g.add_argument("--annotator_temperature", type=float, default=0.0,
                   help="0 = the annotator's single most likely label")
    g.add_argument("--annotator_max_tokens", type=int, default=8)
    args = ap.parse_args()

    run = runlog.Run(config.HERE, "step1_sft_data", args.run_name, config.as_dict(args))
    mcfg = config.meeting_config(args)
    llm = llm_mod.make_llm(args.llm, args.llm_dtype, args.llm_device_map)
    store = runlog.Conversations(run)
    done = store.keys()

    jobs = []
    for split in ("train", "valid"):
        scenarios = data.load(split)
        if args.limit:
            scenarios = scenarios[:args.limit]
        jobs += [(split, s) for s in scenarios]
    run.log("step 1: %d meetings (%d already done), model %s"
            % (len(jobs), len(done), args.llm))

    todo = [(i, split, s) for i, (split, s) in enumerate(jobs, 1)
            if "%s/%s" % (split, s["uid"]) not in done]

    def one(job):
        _, split, scenario = job
        record = episode.run_episode(scenario, llm, args, mcfg,
                                     choose_act=lambda view: (None, None),
                                     use_critic=False)
        record["key"], record["split"] = "%s/%s" % (split, scenario["uid"]), split

        # label the chair's turns
        rows = []
        for idx, turn in enumerate(record["transcript"]):
            if not turn["is_chair"]:
                continue
            before = record["transcript"][:idx]
            row = {"uid": scenario["uid"], "split": split, "t": turn["t"],
                   "state": prompts.planner_state(scenario, before),
                   "utterance": turn["text"]}
            if turn["kind"] != "say":
                row.update(act=prompts.SETTLING_ACT, labelled_by="rule", annotator_reply="")
            else:
                reply = llm.chat(prompts.annotate(scenario, before, turn["text"]),
                                 max_tokens=args.annotator_max_tokens,
                                 temperature=args.annotator_temperature, n=1)[0]
                act = prompts.parse_act(reply)
                row.update(act=act or "ask", annotator_reply=reply,
                           labelled_by="annotator" if act else "fallback")
            rows.append(row)
        record["sft_rows"] = rows
        return record

    def finished(job, record):
        store.add(record)
        s = record["summary"]
        run.log("[%d/%d] %s  pass %.2f  settled %d  reveals %d/%d  acts %s"
                % (job[0], len(jobs), record["key"], s["checks_frac"], s["settled"],
                   s["required_revealed"], s["required_reveals"],
                   [r["act"] for r in record["sft_rows"]]))

    localmodel.run_jobs(
        todo, one, localmodel.workers(args.workers, llm), finished,
        lambda job: runlog.set_seed(runlog.episode_seed(args.seed, "step1", job[2]["uid"])))

    records = store.records
    rows = [r for rec in records for r in rec["sft_rows"]]
    counts = {split: dict(collections.Counter(r["act"] for r in rows if r["split"] == split))
              for split in ("train", "valid")}
    by_position = collections.defaultdict(collections.Counter)
    for rec in records:
        for n, r in enumerate(rec["sft_rows"], 1):
            by_position["chair turn %d" % n][r["act"]] += 1
    fallback = sum(r["labelled_by"] == "fallback" for r in rows)

    warnings = []
    for act in prompts.ACT_NAMES:
        n = counts["train"].get(act, 0)
        if n < 20:
            warnings.append("only %d training turns are labelled '%s': the planner cannot "
                            "learn an act it almost never sees" % (n, act))
    if rows and fallback / len(rows) > 0.05:
        warnings.append("the annotator's reply was unreadable for %.1f%% of turns (those "
                        "were labelled 'ask')" % (100.0 * fallback / len(rows)))

    results = {
        "n_meetings": len(records), "n_labelled_turns": len(rows),
        "label_counts": counts,
        "label_counts_by_chair_turn": {k: dict(v) for k, v in sorted(by_position.items())},
        "labelled_by": dict(collections.Counter(r["labelled_by"] for r in rows)),
        "no_planner_chair": {split: metrics.summarise(
            [r for r in records if r["split"] == split]) for split in ("train", "valid")},
        "warnings": warnings,
    }
    run.save_json("sft_data.json", rows)
    store.finalise()
    runlog.plot_bars(run.path("label_distribution.png"), "Act labels of the chair's turns",
                     "turns", prompts.ACT_NAMES,
                     {split: [counts[split].get(a, 0) for a in prompts.ACT_NAMES]
                      for split in ("train", "valid")})
    run.save_json("results.json", results)

    run.log("\nlabelled turns: %d  (train %s, valid %s)"
            % (len(rows), counts["train"], counts["valid"]))
    run.log(metrics.format_table(results["no_planner_chair"]["train"],
                                 "no-planner chair, train"))
    for w in warnings:
        run.log("WARNING: " + w)
    run.log("\nstep 1 done -> %s" % run.dir)
    run.log("next: python ppdpp/step2_sft.py")


if __name__ == "__main__":
    main()
