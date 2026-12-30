"""Runs all four steps, every corpus, the switches and the comparison on a handful of
scenarios, with a scripted expert.

    python smoke_test.py

A few minutes, no GPU, no model download, no network, no API key. It proves the scripts
run end to end and write every file they promise - it says nothing about results.

Run it ON THE MACHINE YOU WILL TRAIN ON before a real run: there the student is a small
random model (`--llm tiny`), so the real PyTorch + peft code of step 2 runs - LoRA on the
model, the loss, the optimiser, saving an adapter, loading it back, generating through
it with the adapters on and off. Where PyTorch is not installed it falls back to
`--llm mock`, which skips that code: a pass then says nothing about student.py.
"""
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = "smoke_test"

GEN = ["config.json", "log.txt", "results.json", "conversations.json", "corpus.jsonl",
       "kept_meetings.json", "strategy_mix.png", "attempts.png", "filter_agreement.png",
       "pass_by_strategy.png"]
TRAIN = ["config.json", "log.txt", "results.json", "train_log.json", "eval_log.json",
         "conversations.json", "probes.png",
         "held_out_examples.json", "loss.png", "lr.png", "grad_norm.png",
         "token_lengths.png", "student/student.json", "checkpoints/epoch1/student.json",
         "checkpoints/epoch2/student.json", "checkpoints/best/student.json",
         "checkpoints/final/student.json"]
PLAY = ["config.json", "log.txt", "results.json", "conversations.json", "turns.json",
        "paper_table.txt", "info_metrics.json", "info_metrics.png", "coverage_by_turn.png",
        "rows.png"]
VALID = PLAY + ["valid_table.txt", "valid_by_epoch.png"] + [
    "%s_%s.png" % (p, r) for p in ("by_domain", "by_participants")
    for r in ("untrained", "epoch1", "epoch2")]
TEST = PLAY + ["by_domain.png", "by_participants.png"]
CORPORA = ("dsi", "raw", "nsi", "ssi", "paper")
EXPECT = {("step1_generate", "%s_%s" % (NAME, c)): GEN + (
    ["signal_at_decisions.png"] if c in ("dsi", "paper") else []) + (
    [] if c == "paper" else ["filter_vs_verifier.png"]) for c in CORPORA}
EXPECT.update({("step2_train", "%s_%s" % (NAME, c)): TRAIN for c in ("dsi", "raw", "paper")})
EXPECT[("step3_validate", NAME + "_dsi")] = VALID
EXPECT.update({("step4_evaluate", "%s_%s" % (NAME, r)): TEST for r in (
    "untrained", "student_dsi", "student_raw", "student_paper", "student_sampled",
    "untrained_chair", "teacher_dsi", "teacher_nsi")})
EXPECT[("compare", NAME)] = ["comparison.json", "comparison.txt", "comparison.png"]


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

    def n(x):
        return "%s_%s" % (NAME, x)

    expert = ["--expert_llm", "mock", "--seed", "1"]
    gen = ["step1_generate.py", "--limit", "10"] + expert
    train = ["step2_train.py", "--llm", student, "--epochs", "2", "--batch_size", "8",
             "--probe_meetings", "2", "--seed", "1"]
    test = ["--split", "test", "--limit", "6", "--seed", "1"]
    steps = [
        # ---- step 1: how many calls, then the four corpora at the defaults
        gen + ["--corpus", "dsi", "--dry_run"],
        gen + ["--corpus", "dsi", "--run_name", n("dsi")],
        gen + ["--corpus", "raw", "--run_name", n("raw"), "--workers", "2"],
        gen + ["--corpus", "nsi", "--run_name", n("nsi")],
        gen + ["--corpus", "ssi", "--run_name", n("ssi")],
        # ---- step 1 with every switch turned to the plan's first column (closest to
        #      the paper): rate from the opening with the expert's own rating, the
        #      three-call workflow, the settlement injected, stop at the first attempt
        #      that passes, every action an example, the chair only
        gen + ["--corpus", "dsi", "--run_name", n("paper"), "--who", "chair", "--signal",
               "rating", "--rate_from", "opening", "--inject_settlement", "--nsi_calls",
               "3", "--keep", "best", "--corpus_actions", "all", "--filter", "verifier"],
        # ---- step 2: one student per corpus
        train + ["--corpus_run", n("dsi")],
        train + ["--corpus_run", n("raw")],
        train + ["--corpus_run", n("paper"), "--val_split", "scenario", "--checkpoint",
                 "final", "--scheduler", "constant", "--lora_r", "8", "--lora_alpha", "16",
                 "--lr", "5e-5", "--eval_steps", "2"],
        # ---- step 3: every checkpoint on valid
        ["step3_validate.py", "--train_run", n("dsi"), "--limit", "4", "--seed", "1"],
        # ---- step 4: one run per row
        ["step4_evaluate.py", "--arm", "untrained", "--llm", student, "--run_name",
         n("untrained")] + test,
        ["step4_evaluate.py", "--arm", "student", "--train_run", n("dsi"), "--run_name",
         n("student_dsi")] + test,
        ["step4_evaluate.py", "--arm", "student", "--train_run", n("raw"), "--run_name",
         n("student_raw")] + test,
        ["step4_evaluate.py", "--arm", "student", "--train_run", n("paper"), "--run_name",
         n("student_paper")] + test,
        ["step4_evaluate.py", "--arm", "untrained", "--llm", student, "--who", "chair",
         "--run_name", n("untrained_chair")] + test,
        # ---- another checkpoint of the same run, sampled like the other baselines
        ["step4_evaluate.py", "--arm", "student", "--adapter",
         os.path.join("runs", "step2_train", n("dsi"), "checkpoints", "epoch1"),
         "--student_temperature", "-1", "--sdiv", "bow", "--run_name",
         n("student_sampled")] + test,
        # ---- the expert itself with the injection left on
        ["step4_evaluate.py", "--arm", "teacher", "--corpus", "dsi", "--run_name",
         n("teacher_dsi")] + test + ["--expert_llm", "mock"],
        ["step4_evaluate.py", "--arm", "teacher", "--corpus", "nsi", "--signal", "rating",
         "--nsi_calls", "3", "--run_name", n("teacher_nsi")] + test
        + ["--expert_llm", "mock"],
        # ---- the rows against the untrained model, scenario by scenario
        ["compare.py", "--name", NAME, "--baseline", n("untrained"), "--runs",
         n("untrained"), n("student_raw"), n("student_dsi"), n("teacher_dsi")],
    ]
    for cmd in steps:
        print("=" * 100 + "\npython " + " ".join(cmd) + "\n" + "=" * 100, flush=True)
        done = subprocess.run([sys.executable, os.path.join(HERE, cmd[0])] + cmd[1:],
                              cwd=HERE)
        if done.returncode != 0:
            raise SystemExit("\nSMOKE TEST FAILED at: python %s" % " ".join(cmd))

    # a finished run must refuse to be overwritten, and an interrupted one must resume
    # without replaying what it already has
    first = gen + ["--corpus", "dsi", "--run_name", n("dsi")]
    again = subprocess.run([sys.executable, os.path.join(HERE, first[0])] + first[1:],
                           cwd=HERE, capture_output=True, text=True)
    if again.returncode == 0 or "already holds a finished run" not in again.stderr:
        raise SystemExit("\nSMOKE TEST FAILED: a finished run was not protected")
    os.remove(os.path.join(HERE, "runs", "step1_generate", n("dsi"), "results.json"))
    resumed = subprocess.run([sys.executable, os.path.join(HERE, first[0])] + first[1:],
                             cwd=HERE, capture_output=True, text=True)
    if resumed.returncode != 0 or "(10 already done)" not in resumed.stdout:
        raise SystemExit("\nSMOKE TEST FAILED: a restarted run replayed its meetings:\n%s"
                         % (resumed.stdout[-600:] + resumed.stderr[-600:]))
    other = subprocess.run([sys.executable, os.path.join(HERE, first[0])] + first[1:]
                           + ["--max_attempts", "2"], cwd=HERE, capture_output=True,
                           text=True)
    if other.returncode == 0:
        raise SystemExit("\nSMOKE TEST FAILED: a run was continued with other settings")

    for corpus_name, who in (("dsi", "all"), ("raw", "all"), ("paper", "chair")):
        with open(os.path.join(HERE, "runs", "step2_train", n(corpus_name), "student",
                               "student.json"), encoding="utf-8") as f:
            meta = json.load(f)
        want = "dsi" if corpus_name == "paper" else corpus_name
        if meta.get("corpus") != want or meta.get("who") != who:
            raise SystemExit("\nSMOKE TEST FAILED: the student of %s does not record its "
                             "corpus and who it plays: %s" % (corpus_name, meta))

    missing = []
    for (step, name), files in EXPECT.items():
        for f in files:
            if f.endswith(".png") and not plots:
                continue
            if not os.path.exists(os.path.join(HERE, "runs", step, name, f)):
                missing.append("%s/%s/%s" % (step, name, f))
    if missing:
        raise SystemExit("\nSMOKE TEST FAILED: missing output files: %s" % missing)
    print("\nWarnings printed above are expected: the scripted expert writes poor turns on "
          "purpose%s." % ("" if student == "mock" else
                          ", and the small random student writes noise"))
    print("SMOKE TEST PASSED (student: %s; training code %s). Outputs are in runs/*/%s* - "
          "safe to delete." % (student, "tested" if student == "tiny" else "NOT tested",
                               NAME))


if __name__ == "__main__":
    main()
