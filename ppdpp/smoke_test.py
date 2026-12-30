"""Runs all four steps on a handful of scenarios with a scripted language model.

    python ppdpp/smoke_test.py

About a minute, no GPU, no model download. It proves the scripts run end to end and write
every file they promise - it says nothing about results. Run it on the machine you will
train on before starting a real run: there it uses a small random RoBERTa (`--planner
tiny`), so the PyTorch training code is exercised too. Where PyTorch is not installed it
falls back to `--planner stub`, which skips that code.
"""
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = "smoke_test"

EXPECT = {
    "step1_sft_data": ["config.json", "log.txt", "results.json", "sft_data.json",
                       "conversations.json", "label_distribution.png"],
    "step2_sft": ["config.json", "log.txt", "results.json", "predictions.json",
                  "conversations.json", "planner/planner.json", "loss.png",
                  "valid_metrics.png", "confusion_matrix.png", "probes.png"],
    "step3_rl": ["config.json", "log.txt", "results.json", "train_log.json",
                 "conversations.json", "valid_conversations.json",
                 "planner_best/planner.json", "loss.png", "reward.png", "pass_rate.png",
                 "acts.png"],
    "step4_evaluate": ["config.json", "log.txt", "results.json", "conversations.json",
                       "paper_table.txt", "by_domain.png", "by_participants.png",
                       "acts.png"],
}


def main():
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        planner = "tiny"
    except Exception as e:
        planner = "stub"
        print("PyTorch/transformers not usable here (%s): using --planner stub, so the "
              "neural planner code is NOT tested by this run.\n" % type(e).__name__)
    try:
        import matplotlib  # noqa: F401
        plots = True
    except ImportError:
        plots = False
        print("matplotlib is not installed: plots will be skipped.\n")

    for step in EXPECT:
        shutil.rmtree(os.path.join(HERE, "runs", step, NAME), ignore_errors=True)

    common = ["--llm", "mock", "--run_name", NAME, "--seed", "1"]
    plan = ["--planner", planner]
    steps = [
        ["step1_make_sft_data.py", "--limit", "10"] + common,
        ["step2_sft.py", "--sft_data", NAME, "--epochs", "2", "--batch_size", "4",
         "--lr", "1e-3", "--probe_meetings", "3"] + common + plan,
        ["step3_rl.py", "--sft_run", NAME, "--limit", "10", "--episodes", "24",
         "--eval_every", "12", "--lr", "1e-3"] + common + plan,
        ["step4_evaluate.py", "--rl_run", NAME, "--limit", "12"] + common + plan,
    ]
    for cmd in steps:
        print("=" * 100 + "\npython ppdpp/" + " ".join(cmd) + "\n" + "=" * 100)
        done = subprocess.run([sys.executable, os.path.join(HERE, cmd[0])] + cmd[1:])
        if done.returncode != 0:
            raise SystemExit("\nSMOKE TEST FAILED at %s" % cmd[0])

    missing = []
    for step, files in EXPECT.items():
        for name in files:
            if name.endswith(".png") and not plots:
                continue
            if not os.path.exists(os.path.join(HERE, "runs", step, NAME, name)):
                missing.append("%s/%s" % (step, name))
    if missing:
        raise SystemExit("\nSMOKE TEST FAILED: missing output files: %s" % missing)
    print("\nSMOKE TEST PASSED (planner: %s). Outputs are in ppdpp/runs/*/%s - safe to "
          "delete." % (planner, NAME))


if __name__ == "__main__":
    main()
