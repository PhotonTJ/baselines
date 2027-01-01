"""hb_run.py - HiddenBench as the out-of-distribution test. Nothing is trained.

    python hiddenbench/hb_run.py                    baseline and trained, 3 seeds, then the report
    python hiddenbench/hb_run.py --ckpt <folder>    adapters from a folder with router/ agent/ dm/
    python hiddenbench/hb_run.py --seeds 42         one seed

Every arm and seed is its own process. A crash resumes from the last finished block; finished
parts are skipped, so the same command always continues where it stopped.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import config
import hb_eval
import hb_report
import resume

SEEDS = (42, 43, 44)
MAX_STALLED = 3                 # crashes in a row without a finished block
RESTART_DELAY = 30              # seconds, so the driver frees the dead process's memory


def n_done(arm, seed):
    p = resume.read_json(os.path.join(hb_eval.out_dir(seed), "{}_progress.json".format(arm)))
    return len((p or {}).get("done", []))


def stage(arm, seed, ckpt):
    cmd = [sys.executable, "-u", os.path.join(HERE, "hb_eval.py"), arm, str(seed)]
    cmd += [ckpt] if ckpt else []
    stalled = 0
    while True:
        print("\n>>> HIDDENBENCH  {}  seed {}".format(arm, seed), flush=True)
        before = n_done(arm, seed)
        rc = subprocess.call(cmd, cwd=os.path.dirname(HERE))
        if rc == 0:
            return
        if rc == resume.EXIT_FATAL:
            raise SystemExit("!!! {} seed {}: fatal error, see the log above".format(arm, seed))
        stalled = 0 if n_done(arm, seed) != before else stalled + 1
        if stalled >= MAX_STALLED:
            raise SystemExit("!!! {} seed {} failed {} times without progress (exit code {})"
                             .format(arm, seed, stalled, rc))
        print("!!! exit code {}: restarting in {} s".format(rc, RESTART_DELAY), flush=True)
        time.sleep(RESTART_DELAY)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--arms", nargs="+", default=[config.EVAL.BASELINE, config.EVAL.TRAINED],
                    choices=[config.EVAL.BASELINE, config.EVAL.TRAINED, config.EVAL.LAST])
    ap.add_argument("--ckpt", help="adapter folder; default: this run's own ckpt/best")
    a = ap.parse_args()
    if a.ckpt:
        a.ckpt = os.path.abspath(a.ckpt)
    for seed in a.seeds:
        for arm in a.arms:
            stage(arm, seed, a.ckpt)
    hb_report.main()


if __name__ == "__main__":
    main()
