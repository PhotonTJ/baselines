"""Runs all four steps, the switches and the comparison on a handful of scenarios.

    python smoke_test.py

A few minutes, no GPU, no model download, no network. It proves the scripts run end to end
and write every file they promise - it says nothing about results. Run it ON THE MACHINE YOU
WILL TRAIN ON before a real run.

Twice through the pipeline:
    tiny   a small random Llama: the real steering code - states, prefixes through
           inputs_embeds, the clone loss through the frozen model, PCA of its embeddings.
           Its replies are noise, so no meeting settles and every reward is 0.
    mock   the scripted model, where a prefix in one direction makes the chair ask better
           questions: the same planner and RL code on meetings that do have rewards.

PyTorch is needed for both (DAT has no part that trains without it), transformers for tiny.
"""
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = "smoke_test"

S1 = ["config.json", "log.txt", "results.json", "conversations.json", "planner/planner.json",
      "planner/base.pt", "planner/head.pt", "clone_train_log.json", "clone_eval_log.json",
      "clone_loss.png", "fidelity.png", "action_norms.png", "probes.png"]
COLLECT = ["config.json", "log.txt", "results.json", "conversations.json", "buffer.npz",
           "planner/planner.json", "buffer_rewards.png"]
TRAINED = ["config.json", "log.txt", "results.json", "conversations.json", "buffer.npz",
           "planner/head.pt", "checkpoints/rl_step10/head.pt", "checkpoints/rl_step20/head.pt",
           "rl_train_log.json", "rl_eval_log.json", "critic_check.png", "rl_loss.png",
           "q_values.png", "action_shift.png", "probes.png"]
PLAY = ["config.json", "log.txt", "results.json", "conversations.json", "turns.json",
        "paper_table.txt", "info_metrics.json", "info_metrics.png", "coverage_by_turn.png",
        "rows.png"]
TEST = PLAY + ["by_domain.png", "by_participants.png"]


def n(*parts):
    return "_".join((NAME,) + parts)


def run(cmd, **kw):
    print("=" * 100 + "\npython " + " ".join(cmd) + "\n" + "=" * 100, flush=True)
    return subprocess.run([sys.executable, os.path.join(HERE, cmd[0])] + cmd[1:], cwd=HERE,
                          **kw)


def load(*parts):
    with open(os.path.join(HERE, "runs", *parts), encoding="utf-8") as f:
        return json.load(f)


def pipeline(llm):
    """-> (commands, {(step, run): files})"""
    few = ["--advisor_max_tokens", "12", "--chair_max_tokens", "8", "--settle_max_tokens",
           "16", "--llm_dtype", "float32", "--llm_device_map", "cpu"] if llm == "tiny" else []
    small = ["--planner_hidden", "32", "--action_dim", "8", "--clone_epochs", "2",
             "--clone_batch", "4", "--probe_meetings", "2"]
    rl = ["--rl_steps", "20", "--save_every", "10", "--batch_size", "32", "--probe_meetings",
          "2", "--critic_check", "0.34"]
    a, sel = n(llm), n(llm, "w")
    cmds = [
        ["step1_selfclone.py", "--llm", llm, "--limit", "6", "--run_name", a] + small + few,
        ["step2_rl.py", "--clone_run", a, "--run_name", a, "--limit", "6",
         "--buffer_episodes", "18"] + rl + few,
        ["step3_validate.py", "--rl_run", a, "--limit", "3"] + few,
        ["step4_evaluate.py", "--arm", "unsteered", "--llm", llm, "--split", "test",
         "--limit", "4", "--run_name", n(llm, "unsteered")] + few,
        ["step4_evaluate.py", "--arm", "selfclone", "--rl_run", a, "--limit", "4",
         "--run_name", n(llm, "selfclone")] + few,
        ["step4_evaluate.py", "--arm", "dat", "--rl_run", a, "--limit", "4", "--valid_run", a,
         "--run_name", n(llm, "dat")] + few,
        ["compare.py", "--name", a, "--baseline", n(llm, "unsteered"), "--runs",
         n(llm, "unsteered"), n(llm, "selfclone"), n(llm, "dat")],
        # ---- the switches: W fitted with the clone, everyone steered, settlement plain
        ["step1_selfclone.py", "--llm", llm, "--limit", "3", "--run_name", sel, "--upmap",
         "selfclone", "--steer", "all", "--plain_settlement", "--no_grad_checkpointing"]
        + small + few,
        # ---- collect and train apart, the shaped reward, pure TD3
        ["step2_rl.py", "--clone_run", sel, "--run_name", n(llm, "buffer"), "--stages",
         "collect", "--reward", "shaped", "--limit", "3", "--buffer_episodes", "6"] + few,
        ["step2_rl.py", "--stages", "train", "--buffer_run", n(llm, "buffer"), "--run_name",
         n(llm, "td3"), "--alpha", "0"] + rl + few,
        ["step4_evaluate.py", "--arm", "dat", "--rl_run", n(llm, "td3"), "--checkpoint",
         "last", "--chair_temperature", "0", "--limit", "2", "--run_name", n(llm, "last")]
        + few,
    ]
    expect = {("step1_selfclone", a): S1, ("step1_selfclone", sel): S1,
              ("step2_rl", a): TRAINED + ["buffer_rewards.png"],
              ("step2_rl", n(llm, "buffer")): COLLECT, ("step2_rl", n(llm, "td3")): TRAINED,
              ("step3_validate", a): PLAY + ["checkpoints.png"] + [
                  "by_domain_%s.png" % r for r in ("unsteered", "selfclone", "rl_step10",
                                                   "rl_step20")],
              ("compare", a): ["comparison.json", "comparison.txt", "comparison.png"]}
    expect.update({("step4_evaluate", n(llm, r)): TEST
                   for r in ("unsteered", "selfclone", "dat", "last")})
    return cmds, expect


def inspect(llm, problems):
    a = n(llm)
    arms = {}
    for r in load("step1_selfclone", a, "conversations.json"):
        arms[r["arm"]] = arms.get(r["arm"], 0) + 1
    if arms != {"corpus": 6, "probe_unsteered": 2, "probe_selfclone": 2}:
        problems.append("%s: step 1 conversations %s" % (llm, arms))
    rows = load("step2_rl", a, "conversations.json")
    arms = {}
    for r in rows:
        arms[r["arm"]] = arms.get(r["arm"], 0) + 1
    if arms != {"buffer": 18, "probe_selfclone": 2, "probe_dat": 2}:
        problems.append("%s: step 2 conversations %s" % (llm, arms))
    res = load("step2_rl", a, "results.json")
    chair = sum(t["is_chair"] for r in rows if r["arm"] == "buffer" for t in r["transcript"])
    if res["buffer"]["transitions"] != chair:
        problems.append("%s: %d transitions for %d chair turns"
                        % (llm, res["buffer"]["transitions"], chair))
    clone = [t["dat"]["shift_from_clone"] for r in rows if r["arm"] == "probe_selfclone"
             for t in r["transcript"] if t["is_chair"]]
    noisy = [t["dat"]["shift_from_clone"] for r in rows if r["arm"] == "buffer"
             for t in r["transcript"] if t["is_chair"]]
    if any(clone) or not all(noisy):
        problems.append("%s: noise in the probe or none in the buffer" % llm)
    if not res["critic_check"] or len(res["rl"]["checkpoints"]) != 2:
        problems.append("%s: the critic check or the checkpoints are missing" % llm)
    picked = load("step3_validate", a, "results.json")["selected"]
    if load("step4_evaluate", n(llm, "dat"), "results.json")["checkpoint"] != picked:
        problems.append("%s: step 4 did not play step 3's choice" % llm)
    if load("step4_evaluate", n(llm, "last"), "results.json")["checkpoint"] != "rl_step20":
        problems.append("%s: --checkpoint last" % llm)
    meta = load("step2_rl", n(llm, "td3"), "planner", "planner.json")
    if meta["upmap"] != "selfclone" or meta["steer"] != "all" or meta["steer_settlement"]:
        problems.append("%s: step 1's switches did not reach step 2: %s" % (llm, meta))
    steered = {t["dat"]["steered"] for r in load("step2_rl", n(llm, "buffer"),
                                                 "conversations.json")
               for t in r["transcript"] if t["kind"] != "say"}
    if steered != {False}:
        problems.append("%s: --plain_settlement: a settlement was steered" % llm)
    if any("dat" in t for r in load("step4_evaluate", n(llm, "unsteered"),
                                    "conversations.json") for t in r["transcript"]):
        problems.append("%s: the unsteered row was steered" % llm)


def main():
    try:
        import torch  # noqa: F401
    except Exception as e:  # noqa: BLE001 - a broken install counts as not installed
        raise SystemExit("PyTorch is not usable here (%s). DAT cannot run without it." % e)
    try:
        import matplotlib  # noqa: F401
        plots = True
    except ImportError:
        plots = False
        print("matplotlib is not installed: plots will be skipped.\n")
    models = ["tiny", "mock"]
    try:
        import transformers  # noqa: F401
    except Exception as e:  # noqa: BLE001
        models = ["mock"]
        print("transformers is not usable here (%s): the steering of a real model is NOT "
              "tested by this run.\n" % e)

    problems = []
    for llm in models:
        cmds, expect = pipeline(llm)
        for step, name in expect:
            shutil.rmtree(os.path.join(HERE, "runs", step, name), ignore_errors=True)
        for cmd in cmds:
            if run(cmd).returncode != 0:
                raise SystemExit("\nSMOKE TEST FAILED at: python %s" % " ".join(cmd))
        inspect(llm, problems)
        for (step, name), files in expect.items():
            for f in files:
                if f.endswith(".png") and not plots:
                    continue
                if not os.path.exists(os.path.join(HERE, "runs", step, name, f)):
                    problems.append("missing %s/%s/%s" % (step, name, f))

    # a finished run must refuse to be overwritten, an interrupted one must resume without
    # replaying, a run must not be continued with other settings, and a choice made on part
    # of valid must not be used silently
    cmds, _ = pipeline(models[-1])
    for cmd, step, done in ((cmds[0], "step1_selfclone", "(6 already done)"),
                            (cmds[1], "step2_rl", "(18 already done)")):
        again = run(cmd, capture_output=True, text=True)
        if again.returncode == 0 or "already holds a finished run" not in again.stderr:
            problems.append("%s: a finished run was not protected" % step)
        before = load(step, n(models[-1]), "conversations.json")
        os.remove(os.path.join(HERE, "runs", step, n(models[-1]), "results.json"))
        resumed = run(cmd, capture_output=True, text=True)
        if resumed.returncode != 0 or done not in resumed.stdout or \
                before != load(step, n(models[-1]), "conversations.json"):
            problems.append("%s: a restarted run did not pick up its meetings:\n%s"
                            % (step, (resumed.stdout + resumed.stderr)[-800:]))
    os.remove(os.path.join(HERE, "runs", "step2_rl", n(models[-1]), "results.json"))
    if run(cmds[1] + ["--explore_sigma", "0.5"], capture_output=True,
           text=True).returncode == 0:
        problems.append("a run was continued with other settings")
    run(cmds[1], capture_output=True, text=True)
    part = run(["step4_evaluate.py", "--arm", "dat", "--rl_run", n(models[-1]), "--limit",
                "1", "--run_name", n("refused")], capture_output=True, text=True)
    if part.returncode == 0 or "whole valid split" not in part.stderr:
        problems.append("step 4 used a choice made on part of the valid split")

    if problems:
        raise SystemExit("\nSMOKE TEST FAILED:\n  " + "\n  ".join(problems))
    print("\nWarnings printed above are expected: the scripted model writes poor turns on "
          "purpose and the tiny one writes noise.")
    print("SMOKE TEST PASSED (%s). Outputs are in runs/*/%s* - safe to delete."
          % (" and ".join(models), NAME))


if __name__ == "__main__":
    main()
