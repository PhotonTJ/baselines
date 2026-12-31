"""run.py - the whole experiment in one unattended command that survives crashes.

    python run.py

    1. BASELINE   evaluate.py baseline   untrained Gemma-3-4B router + Gemma-3-12B agents on test
    2. TRAINING   train.py               4 rounds, 6 phases, each followed by validation
    3. TRAINED    evaluate.py trained    the best adapters on validation, on the same test set
    4. REPORT     report.py              baseline vs trained (seen / unseen / total)

Each stage runs in its own Python process, so a stage starts on an empty GPU. Every stage
commits as it goes (training after every optimiser step, evaluation after every block). If
a stage's process dies (OOM, CUDA error, kill), it is restarted from its last commit. A
stage that is already complete is skipped, so re-running `python run.py` at any point
continues where the last run stopped.

It gives up when a stage exits with resume.EXIT_FATAL (bad config or data, a failed
preflight, a checkpoint from another configuration), when MAX_STALLED restarts in a row
made no progress, or on Ctrl+C. Nothing is configurable here; every knob is in config.py.
"""

from __future__ import annotations

import csv
import os
import signal
import subprocess
import sys
import time

import config
import resume

HERE = os.path.dirname(os.path.abspath(__file__))

MAX_ATTEMPTS = 50       # restarts per stage, in total
MAX_STALLED = 3         # consecutive crashes without progress -> give up
RESTART_DELAY = 30      # seconds, so the driver reclaims the dead process's GPU memory


def _fmt(secs):
    h, rem = divmod(int(secs), 3600)
    m, s = divmod(rem, 60)
    return "{}h {:02d}m {:02d}s".format(h, m, s) if h else "{}m {:02d}s".format(m, s)


def _progress(args):
    """A value that changes whenever the stage commits."""
    if args[0] == "train.py":
        ck = resume.committed_dir(os.path.join(config.CKPT_DIR, "latest"))
        st = (resume.read_json(os.path.join(ck, "state.json")) if ck else None) or {}
        return (st.get("round"), st.get("idx"), st.get("gstep"), st.get("done"))
    if args[0] == "evaluate.py":
        p = resume.read_json(os.path.join(config.EVAL_DIR, "{}_progress.json".format(args[1])))
        return len((p or {}).get("done", []))
    return None


def _interrupted(rc):
    return rc in (-signal.SIGINT, 130, 0xC000013A)


def stage(name, args):
    """Run one stage until it exits 0. Raises SystemExit if it cannot."""
    banner = "=" * 78
    t0 = time.time()
    stalled = 0
    for attempt in range(1, MAX_ATTEMPTS + 1):
        print("\n{}\n>>> {}   ({})   attempt {}\n{}".format(
            banner, name, " ".join(args), attempt, banner), flush=True)
        before = _progress(args)
        proc = subprocess.Popen([sys.executable, "-u"] + [os.path.join(HERE, args[0])]
                                + list(args[1:]), cwd=HERE)
        try:
            rc = proc.wait()
        except KeyboardInterrupt:
            proc.wait()
            raise SystemExit("\n!!! interrupted. Re-run `python run.py` to resume.")
        if rc == 0:
            print("\n<<< {} finished in {}".format(name, _fmt(time.time() - t0)), flush=True)
            return time.time() - t0
        if rc == resume.EXIT_FATAL:
            raise SystemExit("\n{}\n!!! {} stopped on a FATAL error (see its log above). "
                             "Restarting cannot fix it.\n{}".format(banner, name, banner))
        if _interrupted(rc):
            raise SystemExit("\n!!! {} was interrupted. Re-run `python run.py` to "
                             "resume.".format(name))
        stalled = 0 if _progress(args) != before else stalled + 1
        if stalled >= MAX_STALLED:
            raise SystemExit("\n{}\n!!! {} crashed {} times in a row without progress (last "
                             "exit code {}). Fix the cause, then re-run `python run.py`.\n{}"
                             .format(banner, name, stalled, rc, banner))
        print("\n!!! {} exited with code {} after {}. Restarting from the last commit in "
              "{}s ({} restart(s) without progress).".format(
                  name, rc, _fmt(time.time() - t0), RESTART_DELAY, stalled), flush=True)
        time.sleep(RESTART_DELAY)
    raise SystemExit("\n!!! {} did not finish in {} attempts.".format(name, MAX_ATTEMPTS))


def baseline_settle_rate():
    p = os.path.join(config.EVAL_DIR, "{}_scenarios.csv".format(config.EVAL.BASELINE))
    if not os.path.isfile(p):
        return None
    with open(p, encoding="utf-8") as f:
        vals = [float(r["settled"]) for r in csv.DictReader(f) if r.get("settled") != ""]
    return sum(vals) / len(vals) if vals else None


def main():
    t0 = time.time()
    print("E6_gemma run.py   {}   python {}".format(config.RUN.NAME, sys.version.split()[0]))
    print("outputs: {}".format(config.path()))
    os.makedirs(config.path(), exist_ok=True)
    times = {}

    times["baseline"] = stage("BASELINE EVAL", ["evaluate.py", config.EVAL.BASELINE])
    rate = baseline_settle_rate()
    if rate is not None:
        print("\n  baseline settle rate on test: {:.3f}".format(rate), flush=True)
        if rate < config.EVAL.SETTLE_WARN:
            print("  [warn] below {:.2f}: many settlements were unreadable. Read settlement_raw "
                  "in eval/baseline_turns.csv before training.".format(
                      config.EVAL.SETTLE_WARN), flush=True)

    times["train"] = stage("TRAINING", ["train.py"])
    times["trained"] = stage("TRAINED EVAL", ["evaluate.py", config.EVAL.TRAINED])
    times["report"] = stage("REPORT", ["report.py"])

    print("\n" + "=" * 78)
    print("ALL DONE   " + "   ".join("{} {}".format(k, _fmt(v)) for k, v in times.items())
          + "   total {}".format(_fmt(time.time() - t0)))
    print("  report      : {}".format(os.path.join(config.REPORT_DIR, "report.log")))
    print("  eval        : {}".format(config.EVAL_DIR))
    print("  training    : {}".format(config.TRAIN_DIR))
    print("  checkpoints : {}".format(config.CKPT_DIR))
    print("=" * 78)


if __name__ == "__main__":
    main()
