"""Runs all four steps, every arm, the switches and the comparison, on a handful of
scenarios with a scripted model.

    python smoke_test.py

About a minute, no GPU, no model download. It proves the scripts run end to end and write
every file they promise - it says nothing about results. Nothing in this baseline is
trained, so unlike the other baselines there is no PyTorch code this test cannot reach;
what it cannot tell you is how a real model follows the prompts. That is what steps 1-3
on the valid scenarios are for.
"""
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = "smoke_test"

BASE = ["config.json", "log.txt", "results.json", "conversations.json", "chair_turns.json",
        "paper_table.txt", "info_metrics.json", "arms.png", "info_metrics.png",
        "coverage_by_turn.png", "calls.png"]
ONE = BASE + ["by_domain.png", "by_participants.png"]
COACH = ["coach_notes.json", "note_length.png", "sections_present.png"]
STATE = ["belief_states.json", "state_size.png", "state_repairs.png"]
EXPECT = {
    ("step1_prompt_arms", NAME): BASE + ["by_domain_%s.png" % a for a in
                                         ("none", "basic", "cot")],
    ("step2_coach", NAME): ONE + COACH,
    ("step3_belief", NAME): ONE + STATE,
    ("step3_belief", NAME + "_self_focused"): ONE + STATE,
    ("step4_evaluate", NAME + "_none"): ONE,
    ("step4_evaluate", NAME + "_basic"): ONE,
    ("step4_evaluate", NAME + "_cot"): ONE,
    ("step4_evaluate", NAME + "_tom_coach"): ONE + COACH,
    ("step4_evaluate", NAME + "_tom_belief"): ONE + STATE,
    ("step4_evaluate", NAME + "_chair_only"): ONE + STATE,
    ("step4_evaluate", NAME + "_paper_tables"): ONE + COACH,
    ("step4_evaluate", NAME + "_none_seed2"): ONE,
    ("compare", NAME): ["comparison.json", "comparison.txt", "comparison.png"],
    ("compare", NAME + "_noise"): ["comparison.json", "comparison.txt"],
}


def main():
    try:
        import matplotlib  # noqa: F401
        plots = True
    except ImportError:
        plots = False
        print("matplotlib is not installed: plots will be skipped.\n")

    for step, name in EXPECT:
        shutil.rmtree(os.path.join(HERE, "runs", step, name), ignore_errors=True)

    model = ["--llm", "mock", "--seed", "1"]
    test = ["--split", "test", "--limit", "8"]
    steps = [
        # ---- the three steps on valid, at their defaults
        ["step1_prompt_arms.py", "--run_name", NAME, "--limit", "6"] + model,
        ["step2_coach.py", "--run_name", NAME, "--limit", "6"] + model,
        ["step3_belief.py", "--run_name", NAME, "--limit", "6"] + model,
        ["step3_belief.py", "--run_name", NAME + "_self_focused", "--state",
         "self_focused", "--limit", "6"] + model,
        # ---- step 4: one run per row of the table
        ["step4_evaluate.py", "--run_name", NAME + "_none", "--arm", "none"] + test + model,
        ["step4_evaluate.py", "--run_name", NAME + "_basic", "--arm", "basic"] + test + model,
        ["step4_evaluate.py", "--run_name", NAME + "_cot", "--arm", "cot"] + test + model,
        ["step4_evaluate.py", "--run_name", NAME + "_tom_coach", "--arm", "tom_coach"]
        + test + model,
        ["step4_evaluate.py", "--run_name", NAME + "_tom_belief", "--arm", "tom_belief"]
        + test + model,
        # ---- the switches: only the chair is prompted; the paper's own tables, no
        #      privacy text, a plain settlement turn, greedy coach
        ["step4_evaluate.py", "--run_name", NAME + "_chair_only", "--arm", "tom_belief",
         "--who", "chair", "--belief_temperature", "0"] + test + model,
        ["step4_evaluate.py", "--run_name", NAME + "_paper_tables", "--arm", "tom_coach",
         "--privacy", "drop", "--no_trigger_line", "--no_settle_scaffold",
         "--coach_temperature", "0"] + test + model,
        # ---- the arms against the control, scenario by scenario
        ["compare.py", "--name", NAME, "--baseline", "none", "--runs"]
        + [NAME + "_" + a for a in ("none", "basic", "cot", "tom_coach", "tom_belief")],
        # ---- the noise floor: the control against itself with another seed
        ["step4_evaluate.py", "--run_name", NAME + "_none_seed2", "--arm", "none",
         "--split", "test", "--limit", "8", "--llm", "mock", "--seed", "2"],
        ["compare.py", "--name", NAME + "_noise", "--by", "run", "--baseline",
         NAME + "_none", "--runs", NAME + "_none", NAME + "_none_seed2"],
    ]
    for cmd in steps:
        print("=" * 100 + "\npython " + " ".join(cmd) + "\n" + "=" * 100, flush=True)
        done = subprocess.run([sys.executable, os.path.join(HERE, cmd[0])] + cmd[1:],
                              cwd=HERE)
        if done.returncode != 0:
            raise SystemExit("\nSMOKE TEST FAILED at: python %s" % " ".join(cmd))

    # a finished run must refuse to be overwritten, and an interrupted one must resume
    again = subprocess.run([sys.executable, os.path.join(HERE, "step2_coach.py"),
                            "--run_name", NAME, "--limit", "6"] + model, cwd=HERE,
                           capture_output=True, text=True)
    if again.returncode == 0 or "already holds a finished run" not in again.stderr:
        raise SystemExit("\nSMOKE TEST FAILED: a finished run was not protected")
    run = os.path.join(HERE, "runs", "step2_coach", NAME)
    os.remove(os.path.join(run, "results.json"))
    resumed = subprocess.run([sys.executable, os.path.join(HERE, "step2_coach.py"),
                              "--run_name", NAME, "--limit", "6"] + model, cwd=HERE,
                             capture_output=True, text=True)
    if resumed.returncode != 0 or "6 already done" not in resumed.stdout:
        raise SystemExit("\nSMOKE TEST FAILED: a restarted run replayed its meetings:\n%s"
                         % (resumed.stdout[-600:] + resumed.stderr[-600:]))

    missing = []
    for (step, name), files in EXPECT.items():
        for f in files:
            if f.endswith(".png") and not plots:
                continue
            if not os.path.exists(os.path.join(HERE, "runs", step, name, f)):
                missing.append("%s/%s/%s" % (step, name, f))
    if missing:
        raise SystemExit("\nSMOKE TEST FAILED: missing output files: %s" % missing)
    print("\nWarnings printed above are expected: the scripted model writes poor turns on "
          "purpose, and says its reasoning aloud now and then so that path runs too.")
    print("SMOKE TEST PASSED. Outputs are in runs/*/%s* - safe to delete." % NAME)


if __name__ == "__main__":
    main()
