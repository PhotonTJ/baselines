"""Runs all four steps, then a second round, on a handful of scenarios with a scripted
dialogue model.

    python smoke_test.py

A minute or two, no GPU, no model download. It proves the scripts run end to end and write
every file they promise - it says nothing about results. Run it on the machine you will
train on before a real run: there the strategist is a small random model (`--strategist
tiny`), so the PyTorch code - generation, the reward-weighted loss, LoRA, saving and
loading a checkpoint, continuing from it in round 2 - is exercised too. Where PyTorch is
not installed it falls back to `--strategist mock`, which skips that code.
"""
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = "smoke_test"

BASE = ["config.json", "log.txt", "results.json"]
EXPECT = {
    "step1_collect": BASE + ["conversations.json", "score_distribution.png",
                             "strategy_lengths.png"],
    "step2_rewards": BASE + ["rl_data.json", "prm_verdicts.json", "conversations.json",
                             "advantages.png", "critical_by_turn.png",
                             "weight_by_score.png"],
    "step3_train": BASE + ["strategist/strategist.json", "train_log.json",
                           "candidates/lr_0.001/strategist.json",
                           "candidates/lr_0.01/strategist.json",
                           "valid_conversations.json", "loss.png", "nll.png", "lr.png",
                           "valid_before_after.png"],
    "step4_evaluate": BASE + ["conversations.json", "strategies.json", "paper_table.txt",
                              "by_domain.png", "by_participants.png"],
}


def main():
    strategist, tuning = "mock", "lora"
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        strategist = "tiny"
        try:
            import peft  # noqa: F401
        except Exception:
            tuning = "full"
            print("peft is not installed: the smoke test uses --tuning full, so the LoRA "
                  "code is NOT tested. Install peft before a real run.\n")
    except Exception as e:
        print("PyTorch/transformers not usable here (%s): using --strategist mock, so the "
              "strategist's PyTorch code is NOT tested by this run.\n" % type(e).__name__)
    try:
        import matplotlib  # noqa: F401
        plots = True
    except ImportError:
        plots = False
        print("matplotlib is not installed: plots will be skipped.\n")

    names = [NAME, NAME + "_round2", NAME + "_base", NAME + "_none"]
    for step in EXPECT:
        for name in names:
            shutil.rmtree(os.path.join(HERE, "runs", step, name), ignore_errors=True)

    llm = ["--llm", "mock", "--seed", "1"]
    strat = ["--strategist", strategist, "--tuning", tuning]
    r2 = NAME + "_round2"
    steps = [
        ["step1_collect.py", "--run_name", NAME, "--limit", "8", "--rollouts", "2"]
        + llm + strat,
        ["step2_rewards.py", "--run_name", NAME, "--collect_run", NAME, "--prm", "mock"],
        ["step3_train.py", "--run_name", NAME, "--rewards_run", NAME, "--epochs", "2",
         "--batch_size", "4", "--lr", "1e-3", "1e-2", "--valid_meetings", "4"] + llm + strat,
        ["step4_evaluate.py", "--run_name", NAME, "--train_run", NAME, "--limit", "8"] + llm,
        ["step4_evaluate.py", "--run_name", NAME + "_base", "--policy", "base",
         "--limit", "4"] + llm + strat,
        ["step4_evaluate.py", "--run_name", NAME + "_none", "--policy", "none",
         "--limit", "4"] + llm,
        # round 2: collect with the trained strategist, judge, continue training
        ["step1_collect.py", "--run_name", r2, "--round", "2", "--train_run", NAME,
         "--limit", "4", "--rollouts", "1"] + llm + strat,
        # (with the authors' own weighting rule, so that path runs too)
        ["step2_rewards.py", "--run_name", r2, "--collect_run", r2, "--prm", "mock",
         "--judge_reward", "one", "--advantage_baseline", "none",
         "--advantage_norm", "trajectory"],
        ["step3_train.py", "--run_name", r2, "--rewards_run", r2, "--epochs", "1",
         "--batch_size", "2", "--lr", "1e-3", "--valid_meetings", "0"] + llm + strat,
    ]
    for cmd in steps:
        print("=" * 100 + "\npython " + " ".join(cmd) + "\n" + "=" * 100, flush=True)
        done = subprocess.run([sys.executable, os.path.join(HERE, cmd[0])] + cmd[1:],
                              cwd=HERE)
        if done.returncode != 0:
            raise SystemExit("\nSMOKE TEST FAILED at: python %s" % " ".join(cmd))

    missing = []
    for step, files in EXPECT.items():
        for name in files:
            if name.endswith(".png") and not plots:
                continue
            if not os.path.exists(os.path.join(HERE, "runs", step, NAME, name)):
                missing.append("%s/%s" % (step, name))
    if not os.path.exists(os.path.join(HERE, "runs", "step3_train", r2, "strategist",
                                       "strategist.json")):
        missing.append("step3_train/%s/strategist" % r2)
    if missing:
        raise SystemExit("\nSMOKE TEST FAILED: missing output files: %s" % missing)
    print("\nWarnings printed above are expected: the scripted and the random strategist "
          "write poor strategies on purpose.")
    print("SMOKE TEST PASSED (strategist: %s, tuning: %s). Outputs are in "
          "runs/*/%s* - safe to delete." % (strategist, tuning if strategist == "tiny"
                                              else "not tested", NAME))


if __name__ == "__main__":
    main()
