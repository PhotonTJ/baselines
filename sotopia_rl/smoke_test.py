"""Runs all four steps, the switches and the comparison on a handful of scenarios, with the
scripted model playing the episodes.

    python smoke_test.py

A few minutes, no GPU, no model download, no network, no API key. It proves the scripts
run end to end and write every file they promise - it says nothing about results.

Run it ON THE MACHINE YOU WILL TRAIN ON before a real run: there the policy and the reward
model are a small random model (`--llm tiny`), so the real PyTorch + peft code of step 2
runs - three LoRA adapters on one model, the scalar head, BC, the reward model's MSE,
GRPO's sampling, KL against the frozen copy and update, saving and loading adapters,
generating with adapters on and off. Where PyTorch is not installed it falls back to
`--llm mock`, which skips that code: a pass then says nothing about student.py.
"""
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = "smoke_test"

COLLECT = ["config.json", "log.txt", "results.json", "conversations.json", "labels.jsonl",
           "rewards_by_dimension.png", "episode_scores_goal.png",
           "episode_scores_knowledge.png", "coverage_by_turn.png"]
TRAIN = ["config.json", "log.txt", "results.json", "conversations.json",
         "rm/student.json", "rm/rm_head.pt", "grpo/student.json",
         "checkpoints/grpo_epoch1/student.json", "rm_train_log.json", "rm_eval_log.json",
         "rm_predictions.json", "grpo_log.json", "grpo_samples.jsonl", "rm_loss.png",
         "rm_eval.png", "grpo_reward.png", "grpo_kl.png", "probes.png"]
BC = ["bc/student.json", "checkpoints/bc_epoch1/student.json", "bc_train_log.json",
      "bc_eval_log.json", "bc_loss.png"]
PLAY = ["config.json", "log.txt", "results.json", "conversations.json", "turns.json",
        "paper_table.txt", "info_metrics.json", "info_metrics.png", "coverage_by_turn.png",
        "rows.png"]
TEST = PLAY + ["by_domain.png", "by_participants.png"]


def n(x=""):
    return NAME + ("_" + x if x else "")


EXPECT = {("step1_collect", n()): COLLECT, ("step1_collect", n("llm")): COLLECT,
          ("step2_train", n()): TRAIN + BC + ["checkpoints/bc_epoch2/student.json",
                                             "checkpoints/grpo_epoch2/student.json"],
          ("step2_train", n("goal")): TRAIN,
          ("step2_train", n("settle")): TRAIN + BC,
          ("step2_train", n("gate")): ["results.json", "conversations.json",
                                       "rm/student.json", "rm_eval.png"],
          ("step2_train", n("grpo_only")): [f for f in TRAIN if not f.startswith("rm")],
          ("step3_validate", n()): PLAY + ["by_domain_%s.png" % r for r in
                                           ("untrained", "bc", "grpo_epoch1", "grpo_epoch2")],
          ("compare", NAME): ["comparison.json", "comparison.txt", "comparison.png"]}
EXPECT.update({("step4_evaluate", n(r)): TEST for r in (
    "untrained", "bc", "grpo", "goal", "teacher", "chair_sampled")})


def run(cmd, **kw):
    print("=" * 100 + "\npython " + " ".join(cmd) + "\n" + "=" * 100, flush=True)
    return subprocess.run([sys.executable, os.path.join(HERE, cmd[0])] + cmd[1:], cwd=HERE,
                          **kw)


def load(*parts):
    with open(os.path.join(HERE, "runs", *parts), encoding="utf-8") as f:
        return json.load(f)


def main():
    try:
        import matplotlib  # noqa: F401
        plots = True
    except ImportError:
        plots = False
        print("matplotlib is not installed: plots will be skipped.\n")
    student = "mock"
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        import peft  # noqa: F401
        student = "tiny"
    except Exception as e:  # noqa: BLE001 - a broken install counts as not installed
        print("PyTorch / transformers / peft not usable here (%s): using --llm mock, so "
              "the training code in student.py is NOT tested by this run.\n" % e)
    for step, name in EXPECT:
        shutil.rmtree(os.path.join(HERE, "runs", step, name), ignore_errors=True)

    collect = ["step1_collect.py", "--llm", "mock", "--seed", "1"]
    small = ["--llm", student, "--seed", "1", "--bc_epochs", "2", "--bc_batch_size", "4",
             "--rm_steps", "20", "--rm_eval_steps", "10", "--num_generations", "4",
             "--grpo_max_states", "4", "--probe_meetings", "2", "--cutoff_len", "1024"]
    test = ["--split", "test", "--limit", "4", "--seed", "1"]
    steps = [
        # ---- step 1: the chosen settings; then the paper's LLM attribution with the
        #      settlement labelled, two meetings at a time
        collect + ["--limit", "10", "--run_name", n()],
        collect + ["--limit", "6", "--run_name", n("llm"), "--attribution", "llm",
                   "--label_settlement", "--workers", "2"],
        # ---- step 2: Sotopia-RL; Goal-RL from its BC; settlements as GRPO states,
        #      scored by the verifier; the reward-model gate stopping before GRPO
        ["step2_train.py", "--collect_run", n(), "--run_name", n()] + small,
        ["step2_train.py", "--collect_run", n(), "--run_name", n("goal"), "--stages",
         "rm,grpo", "--bc_from", n(), "--weights", "1,0,0", "--grpo_epochs", "1"] + small,
        ["step2_train.py", "--collect_run", n("llm"), "--run_name", n("settle"),
         "--bc_steps", "3", "--grpo_epochs", "1", "--who", "chair"] + small
        + ["--grpo_max_states", "0", "--num_generations", "2"],
        ["step2_train.py", "--collect_run", n(), "--run_name", n("gate"), "--stages",
         "rm,grpo", "--bc_from", n(), "--rm_gate", "1.01"] + small,
        # GRPO alone, from the BC policy and the reward model of the first run
        ["step2_train.py", "--collect_run", n(), "--run_name", n("grpo_only"), "--stages",
         "grpo", "--bc_from", n(), "--rm_from", n(), "--grpo_epochs", "1"] + small,
        # ---- step 3: every checkpoint on valid
        ["step3_validate.py", "--train_run", n(), "--llm", student, "--limit", "3",
         "--seed", "1"],
        # ---- step 4: the paper's rows, and one checkpoint played for the chair only,
        #      sampled like the other baselines
        ["step4_evaluate.py", "--arm", "untrained", "--llm", student, "--run_name",
         n("untrained")] + test,
        ["step4_evaluate.py", "--arm", "bc", "--train_run", n(), "--run_name", n("bc")] + test,
        ["step4_evaluate.py", "--arm", "grpo", "--train_run", n(), "--run_name",
         n("grpo")] + test,
        ["step4_evaluate.py", "--arm", "grpo", "--train_run", n("goal"), "--run_name",
         n("goal")] + test,
        ["step4_evaluate.py", "--arm", "teacher", "--llm", student, "--episode_llm", "mock",
         "--run_name", n("teacher")] + test,
        ["step4_evaluate.py", "--arm", "grpo", "--adapter",
         os.path.join("runs", "step2_train", n(), "checkpoints", "grpo_epoch1"), "--who",
         "chair", "--student_temperature", "-1", "--run_name", n("chair_sampled")] + test,
        ["compare.py", "--name", NAME, "--baseline", n("untrained"), "--runs",
         n("untrained"), n("bc"), n("grpo"), n("goal")],
    ]
    for cmd in steps:
        if run(cmd).returncode != 0:
            raise SystemExit("\nSMOKE TEST FAILED at: python %s" % " ".join(cmd))

    # a finished run must refuse to be overwritten, an interrupted one must resume without
    # replaying, and a run must not be continued with other settings
    first = collect + ["--limit", "10", "--run_name", n()]
    again = run(first, capture_output=True, text=True)
    if again.returncode == 0 or "already holds a finished run" not in again.stderr:
        raise SystemExit("\nSMOKE TEST FAILED: a finished run was not protected")
    os.remove(os.path.join(HERE, "runs", "step1_collect", n(), "results.json"))
    resumed = run(first, capture_output=True, text=True)
    if resumed.returncode != 0 or "(10 already done)" not in resumed.stdout:
        raise SystemExit("\nSMOKE TEST FAILED: a restarted run replayed its meetings:\n%s"
                         % (resumed.stdout[-600:] + resumed.stderr[-600:]))
    if run(first[:-2] + ["--run_name", n(), "--judge_temperature", "0.5"],
           capture_output=True, text=True).returncode == 0:
        raise SystemExit("\nSMOKE TEST FAILED: a run was continued with other settings")

    problems = []
    res = load("step2_train", n(), "results.json")
    rows = {r["arm"] for r in load("step2_train", n(), "conversations.json")}
    if rows != {"probe_untrained", "probe_bc", "probe_grpo_epoch1", "probe_grpo_epoch2"}:
        problems.append("step 2 probe meetings: %s" % sorted(rows))
    if set(res["probes"]["rows"]) != {"untrained", "bc", "grpo_epoch1", "grpo_epoch2"}:
        problems.append("step 2 probe results: %s" % sorted(res["probes"]["rows"]))
    meta = load("step2_train", n(), "grpo", "student.json")
    if meta.get("stage") != "grpo" or meta.get("weights", {}).get("knowledge") != 1.0:
        problems.append("grpo/student.json: %s" % meta)
    goal = load("step2_train", n("goal"), "grpo", "student.json")
    if goal.get("weights") != {"goal": 1.0, "knowledge": 0.0, "relationship": 0.0} or \
            not goal.get("bc", "").endswith(os.path.join(n(), "bc")):
        problems.append("Goal-RL's policy does not record its weights and its BC: %s" % goal)
    if load("step4_evaluate", n("goal"), "results.json")["name"].split(" ")[0] != "Goal-RL":
        problems.append("the Goal-RL row is not named Goal-RL")
    gate = load("step2_train", n("gate"), "results.json")
    if "grpo" in gate or not any("stopped before GRPO" in w for w in gate["warnings"]) or \
            os.path.exists(os.path.join(HERE, "runs", "step2_train", n("gate"), "grpo")):
        problems.append("--rm_gate did not stop the run before GRPO")
    alone = load("step2_train", n("grpo_only"), "results.json")
    if alone["rm"]["best"] != res["rm"]["best"] or alone["rm"]["from"] != alone["rm_from"] or \
            len(alone["grpo"]["checkpoints"]) != 1:
        problems.append("GRPO alone did not use the first run's reward model: %s" % alone["rm"])
    settle_states = sum(1 for line in open(os.path.join(
        HERE, "runs", "step2_train", n("settle"), "grpo_samples.jsonl"), encoding="utf-8")
        if json.loads(line)["kind"] == "settle")
    if not settle_states:
        problems.append("with --label_settlement no settlement was a GRPO state")
    lab = load("step1_collect", n("llm"), "results.json")
    if lab["llm_calls"]["attribution"] == 0 or lab["actions"]["unlabelled_settlements"]:
        problems.append("--attribution llm / --label_settlement: %s" % lab["llm_calls"])
    for step, name in EXPECT:
        for f in EXPECT[(step, name)]:
            if f.endswith(".png") and not plots:
                continue
            if not os.path.exists(os.path.join(HERE, "runs", step, name, f)):
                problems.append("missing %s/%s/%s" % (step, name, f))
    if problems:
        raise SystemExit("\nSMOKE TEST FAILED:\n  " + "\n  ".join(problems))
    print("\nWarnings printed above are expected: the scripted model writes poor turns on "
          "purpose%s." % ("" if student == "mock" else
                          ", and the small random policy writes noise"))
    print("SMOKE TEST PASSED (policy: %s; training code %s). Outputs are in runs/*/%s* - "
          "safe to delete." % (student, "tested" if student == "tiny" else "NOT tested",
                               NAME))


if __name__ == "__main__":
    main()
