"""STEP 4 of 4 - run the trained planner on the whole test set and write the paper numbers.

    python ppdpp/step4_evaluate.py --llm Qwen/Qwen3-8B --policy rl --split test --seed 1

The planner acts greedily. Scores come from the dataset's own executable checks
(common/verifier.py), the same grader every baseline and the main method are scored by.

--policy   rl      the best checkpoint of step 3 (the PPDPP baseline)
           sft     the warm-started planner of step 2, before any RL
           none    no planner: the chair gets no act (the control PPDPP is compared to)
           random  a uniformly random act at each chair turn
--split    test (335 = 135 seen + 200 unseen)  |  test_seen  |  test_unseen  |  valid  |
           train  |  all (the entire dataset, 1100)

Writes runs/step4_evaluate/<run_name>/:
    results.json         Pass Rate / Solved / Content / Prov. / Turns for seen, unseen and
                         total, by domain and by meeting size, plus PPDPP's own numbers
                         (critic reward, acts used)
    conversations.json   every meeting, turn by turn, with the settlement and each check
    paper_table.txt      the row to paste into the table
    by_domain.png, by_participants.png, acts.png
"""
import collections
import os
import random

import config
from common import data, llm as llm_mod, localmodel, metrics, runlog
from ppdpp import episode, planner as planner_mod, prompts


def main():
    ap = config.parser(__doc__.split("\n\n")[0], planner=True, critic=True)
    g = ap.add_argument_group("step 4")
    g.add_argument("--policy", default="rl", choices=["rl", "sft", "none", "random"])
    g.add_argument("--split", default="test",
                   choices=["test", "test_seen", "test_unseen", "valid", "train", "all"])
    g.add_argument("--rl_run", default="latest", help="a step-3 run name, or 'latest'")
    g.add_argument("--sft_run", default="latest", help="a step-2 run name, or 'latest'")
    g.add_argument("--no_critic", action="store_true",
                   help="skip PPDPP's critic (it does not affect the paper numbers; "
                        "skipping it makes the run faster)")
    args = ap.parse_args()

    cfg = config.as_dict(args)
    planner, source = None, None
    if args.policy == "rl":
        source = os.path.join(runlog.find_run(config.HERE, "step3_rl", args.rl_run),
                              "planner_best")
    elif args.policy == "sft":
        source = os.path.join(runlog.find_run(config.HERE, "step2_sft", args.sft_run),
                              "planner")
    cfg["planner_checkpoint"] = source
    run = runlog.Run(config.HERE, "step4_evaluate", args.run_name, cfg)
    mcfg = config.meeting_config(args)

    scenarios = data.load(args.split)
    if args.limit:
        scenarios = scenarios[:args.limit]
    llm = llm_mod.make_llm(args.llm, args.llm_dtype, args.llm_device_map,
                           reserve=6)               # GB: the planner runs beside it
    if source:
        planner = planner_mod.make_planner(args, prompts.ACT_NAMES)
        planner.load(source)

    def chooser(scenario):
        # one stream per meeting, so random acts do not depend on the playing order
        rng = random.Random(runlog.episode_seed(args.seed, "act", scenario["uid"]))

        def choose_act(view):
            if args.policy == "none":
                return None, None
            if args.policy == "random":
                return rng.choice(prompts.ACT_NAMES), None
            return planner.select(view, greedy=True)
        return choose_act

    store = runlog.Conversations(run)
    done = store.keys()
    run.log("step 4: policy %s, split %s, %d meetings (%d already done), planner %s"
            % (args.policy, args.split, len(scenarios), len(done), source))
    todo = [(i, s) for i, s in enumerate(scenarios, 1) if s["uid"] not in done]

    def one(job):
        record = episode.run_episode(job[1], llm, args, mcfg, chooser(job[1]),
                                     use_critic=not args.no_critic)
        record["key"] = job[1]["uid"]
        return record

    def finished(job, record):
        i, scenario = job
        store.add(record)
        s = record["summary"]
        run.log("[%d/%d] %s  acts %s  pass %.2f  solved %d  turns %s  revealed %d/%d"
                % (i, len(scenarios), scenario["uid"], record["ppdpp"]["acts"],
                   s["checks_frac"], s["success"], s["turns_to_settle"],
                   s["required_revealed"], s["required_reveals"]))

    localmodel.run_jobs(
        todo, one, localmodel.workers(args.workers, llm), finished,
        lambda job: runlog.set_seed(runlog.episode_seed(args.seed, "eval", job[1]["uid"])))
    records = store.records
    summary = metrics.summarise(records)
    finals = [r["ppdpp"]["final_critic_reward"] for r in records
              if r["ppdpp"]["final_critic_reward"] is not None]
    acts = collections.Counter(a if a else "(no act)" for r in records
                               for a in r["ppdpp"]["acts"])
    acts_by_turn = collections.defaultdict(collections.Counter)
    for r in records:
        for n, a in enumerate(r["ppdpp"]["acts"], 1):
            acts_by_turn["decision %d" % n][a if a else "(no act)"] += 1
    problems = collections.Counter(p["what"].split(":")[0].split(" of PF")[0]
                                   for r in records for p in r["problems"])
    verdicts = collections.Counter(
        v for r in records for st in r["ppdpp"]["steps"]
        if st["critic"]["kind"] == "judged" for v in st["critic"]["verdicts"])

    results = {
        "policy": args.policy, "split": args.split, "llm": args.llm,
        "planner_checkpoint": source, "n_meetings": len(records),
        "metrics": summary,
        "ppdpp": {
            "mean_final_critic_reward": round(sum(finals) / len(finals), 4)
            if finals else None,
            "critic_verdicts": dict(verdicts),
            "acts": dict(acts),
            "acts_by_decision": {k: dict(v) for k, v in sorted(acts_by_turn.items())},
            "mean_planner_decisions_per_meeting": round(
                sum(len(r["ppdpp"]["acts"]) for r in records) / max(1, len(records)), 3),
        },
        "model_output_problems": dict(problems),
        "llm_calls": sum(r["summary"]["llm_calls"] for r in records),
    }

    name = {"rl": "PPDPP", "sft": "PPDPP (warm start only)", "none": "No planner",
            "random": "Random acts"}[args.policy]
    cols = ("pass_rate", "solved", "content", "prov", "turns")
    lines = ["%-26s" % "Method" + "".join(
        "%-52s" % ("%s (n = %d)" % (g.capitalize(), summary["by_group"][g]["n"]))
        for g in ("seen", "unseen") if g in summary["by_group"]) + "Total (n = %d)"
        % summary["total"]["n"]]
    cells = []
    for row in [summary["by_group"].get("seen"), summary["by_group"].get("unseen"),
                summary["total"]]:
        if row:
            cells.append("  ".join("%s %s" % (c, "-" if row[c] is None else "%.3f" % row[c])
                                   for c in cols))
    lines.append("%-26s" % name + "   |   ".join(cells))
    lines.append("")
    lines.append("tab-separated (pass_rate, solved, content, prov, turns per group):")
    lines.append("\t".join([name] + [
        "-" if row[c] is None else "%.4f" % row[c]
        for row in [summary["by_group"].get("seen"), summary["by_group"].get("unseen"),
                    summary["total"]] if row for c in cols]))
    with open(run.path("paper_table.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    store.finalise()
    domains = list(summary["by_domain"])
    runlog.plot_bars(run.path("by_domain.png"), "%s: by domain" % name, "score", domains, {
        "pass rate": [summary["by_domain"][d]["pass_rate"] for d in domains],
        "solved": [summary["by_domain"][d]["solved"] for d in domains]})
    sizes = list(summary["by_participants"])
    runlog.plot_bars(run.path("by_participants.png"), "%s: by number of participants" % name,
                     "score", sizes, {
        "pass rate": [summary["by_participants"][k]["pass_rate"] for k in sizes],
        "solved": [summary["by_participants"][k]["solved"] for k in sizes]})
    runlog.plot_bars(run.path("acts.png"), "%s: acts chosen" % name, "planner decisions",
                     sorted(acts), {"count": [acts[a] for a in sorted(acts)]})
    run.save_json("results.json", results)

    run.log("")
    run.log(metrics.format_table(summary, name))
    run.log("\nacts: %s   mean final critic reward: %s"
            % (dict(acts), results["ppdpp"]["mean_final_critic_reward"]))
    if problems:
        run.log("model output problems: %s" % dict(problems))
    run.log("\nstep 4 done -> %s" % run.dir)


if __name__ == "__main__":
    main()
