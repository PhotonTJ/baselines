"""Run the baselines' steps on every GPU of this machine.

    python run_all.py --list                 what there is to run and what is finished
    python run_all.py                        run everything that is not finished yet
    python run_all.py --only ppdpp epo       some baselines, or single jobs (epo.step1)
    python run_all.py --name trial --limit 20
                                             a short trial of everything

Each job is one command of docs/run_commands.md and gets ONE GPU. With two GPUs two jobs
run at any time: a step starts as soon as the steps it needs are finished and a GPU is
free. Within a job many meetings are played at once (localmodel.py): 128 where vLLM
generates, 32 with transformers. With one GPU the jobs run one after another; that is the
fast way, because vLLM uses the whole GPU for one job.

A job is finished when its run folder, <baseline>/runs/<step>/<run name>/, has a
results.json. So the same command started again goes on where it stopped. If a job fails,
the jobs that need it are left out, the others go on, and its output is in
run_logs/<name>/<job>.log.

Every model is local; no job calls an API. SOTOPIA-Omega's step 1 uses Qwen3.5-9B, which
runs through vLLM (requirements-vllm.txt) or through transformers 5.6 or newer
(requirements.txt). If neither is there, give that step the Python of another environment:
    python run_all.py --expert_python /path/to/envs/qwen35/bin/python
--raw adds SOTOPIA-Omega's control corpus and its student.
"""
import argparse
import datetime
import os
import shlex
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
NO_RESUME = ("ppdpp.step2", "rl.step2", "rl.goal_step2")     # these must start over


class Job:
    def __init__(self, name, folder, script, args="", needs=(), run="", step=""):
        self.name, self.folder, self.script, self.args = name, folder, script, args
        self.needs, self.run, self.python = list(needs), run, sys.executable
        self.step = step or script[:-3]
        self.state, self.proc, self.log, self.start, self.slot = "waiting", None, None, 0, None

    @property
    def dir(self):
        return os.path.join(HERE, self.folder, "runs", self.step, self.run)

    @property
    def finished(self):
        return os.path.exists(os.path.join(self.dir, "results.json"))

    def command(self, extra):
        return [self.python, "-u", self.script, "--run_name", self.run] \
            + shlex.split(self.args) + extra


def all_jobs(name, corpora=("dsi",)):
    n, jobs = name, []

    def add(*a, **kw):
        kw.setdefault("run", n)
        jobs.append(Job(*a, **kw))

    f = "ppdpp"
    add("ppdpp.step1", f, "step1_make_sft_data.py", step="step1_sft_data")
    add("ppdpp.step2", f, "step2_sft.py", "--sft_data " + n, ["ppdpp.step1"])
    add("ppdpp.step3", f, "step3_rl.py", "--sft_run " + n, ["ppdpp.step2"])
    add("ppdpp.rl", f, "step4_evaluate.py", "--policy rl --rl_run " + n, ["ppdpp.step3"],
        run=n + "_rl")
    add("ppdpp.sft", f, "step4_evaluate.py", "--policy sft --sft_run " + n, ["ppdpp.step2"],
        run=n + "_sft")
    add("ppdpp.none", f, "step4_evaluate.py", "--policy none", run=n + "_none")

    f = "epo"
    add("epo.step1", f, "step1_collect.py")
    add("epo.step2", f, "step2_rewards.py", "--collect_run " + n, ["epo.step1"])
    add("epo.step3", f, "step3_train.py", "--rewards_run " + n, ["epo.step2"])
    add("epo.rl", f, "step4_evaluate.py", "--policy rl --train_run " + n, ["epo.step3"],
        run=n + "_rl")
    add("epo.base", f, "step4_evaluate.py", "--policy base", run=n + "_base")
    add("epo.none", f, "step4_evaluate.py", "--policy none", run=n + "_none")

    f = "sotopia_tom"
    add("tom.step1", f, "step1_prompt_arms.py")
    add("tom.step2", f, "step2_coach.py")
    add("tom.step3", f, "step3_belief.py")
    for arm in ("tom_belief", "tom_coach", "cot", "basic", "none"):
        add("tom." + arm, f, "step4_evaluate.py", "--arm " + arm, run="%s_%s" % (n, arm))

    f = "sotopia_omega"
    for c in corpora:
        r = "%s_%s" % (n, c)
        add("omega.%s_step1" % c, f, "step1_generate.py", "--corpus " + c, run=r)
        add("omega.%s_step2" % c, f, "step2_train.py", "--corpus_run " + r,
            ["omega.%s_step1" % c], run=r)
        add("omega.%s_step3" % c, f, "step3_validate.py", "--train_run " + r,
            ["omega.%s_step2" % c], run=r)
        add("omega.%s_student" % c, f, "step4_evaluate.py", "--arm student --train_run " + r,
            ["omega.%s_step3" % c], run=r + "_student")
    add("omega.untrained", f, "step4_evaluate.py", "--arm untrained", run=n + "_untrained")

    f, goal = "sotopia_rl", n + "_goal"
    add("rl.step1", f, "step1_collect.py")
    add("rl.step2", f, "step2_train.py", "--collect_run " + n, ["rl.step1"])
    add("rl.step3", f, "step3_validate.py", "--train_run " + n, ["rl.step2"])
    for arm in ("grpo", "bc"):
        add("rl." + arm, f, "step4_evaluate.py", "--arm %s --train_run %s" % (arm, n),
            ["rl.step3"], run="%s_%s" % (n, arm))
    add("rl.untrained", f, "step4_evaluate.py", "--arm untrained", run=n + "_untrained")
    add("rl.goal_step2", f, "step2_train.py", "--collect_run %s --stages rm,grpo --bc_from %s "
        "--weights 1,0,0" % (n, n), ["rl.step2"], run=goal)
    add("rl.goal_grpo", f, "step4_evaluate.py", "--arm grpo --train_run " + goal,
        ["rl.goal_step2"], run=goal + "_grpo")

    f = "dat"
    add("dat.step1", f, "step1_selfclone.py")
    add("dat.step2", f, "step2_rl.py", "--clone_run " + n, ["dat.step1"])
    add("dat.step3", f, "step3_validate.py", "--rl_run " + n, ["dat.step2"])
    for arm in ("dat", "selfclone"):
        add("dat." + arm, f, "step4_evaluate.py", "--arm %s --rl_run %s --valid_run %s"
            % (arm, n, n), ["dat.step3"], run="%s_%s" % (n, arm))
    add("dat.unsteered", f, "step4_evaluate.py", "--arm unsteered", run=n + "_unsteered")
    return jobs


def choose(jobs, only):
    """--only: baselines or job names, plus the unfinished jobs they need."""
    if not only:
        return jobs
    by_name = {j.name: j for j in jobs}
    alias = {"sotopia_tom": "tom", "sotopia_omega": "omega", "sotopia_rl": "rl"}
    want, todo = set(), []
    for o in only:
        o = alias.get(o, o)
        got = [j.name for j in jobs if j.name == o or j.name.split(".")[0] == o]
        if not got:
            raise SystemExit("--only %s: no such baseline or job. Jobs: %s"
                             % (o, " ".join(by_name)))
        todo += got
    while todo:
        name = todo.pop()
        if name not in want:
            want.add(name)
            todo += [d for d in by_name[name].needs if not by_name[d].finished]
    return [j for j in jobs if j.name in want]


def find_gpus(asked):
    if asked:
        return [g for g in asked.split(",") if g]
    if os.environ.get("CUDA_VISIBLE_DEVICES"):              # set by a job scheduler
        return os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout
        return out.split()
    except OSError:
        return []


def end(job, how):
    """Signal a job and the processes it started (vLLM runs in one of its own)."""
    if hasattr(os, "killpg"):
        try:
            os.killpg(job.proc.pid, getattr(signal, how))   # its session began with it
        except (ProcessLookupError, PermissionError):
            pass
    elif job.proc.poll() is None:
        job.proc.terminate()


def schedule(jobs, slots, extra, log_dir, poll=2.0):
    """Run `jobs`, one per slot (a GPU id). -> jobs"""
    by_name = {j.name: j for j in jobs}

    def after(j):                           # how many jobs wait for this one
        return len({k.name for k in jobs if j.name in k.needs}
                   | {x for k in jobs if j.name in k.needs for x in names_after(k)})

    def names_after(j):
        return {x for k in jobs if j.name in k.needs for x in {k.name} | names_after(k)}

    def say(text):
        print("%s  %s" % (datetime.datetime.now().strftime("%d %b %H:%M"), text), flush=True)

    os.makedirs(log_dir, exist_ok=True)
    free = list(slots)
    for j in jobs:
        if j.finished:
            j.state = "done"
    order = sorted(jobs, key=lambda j: -after(j))           # what others wait for goes first
    running = []
    try:
        while True:
            for j in order:                                 # what can never start
                if j.state == "waiting" and any(
                        by_name[d].state in ("failed", "left out")
                        for d in j.needs if d in by_name):
                    j.state = "left out"
                    say("left out   %s (needs %s)" % (j.name, ", ".join(j.needs)))
            for j in order:
                ready = j.state == "waiting" and all(
                    by_name[d].state == "done" for d in j.needs if d in by_name)
                if not ready or not free:
                    continue
                if j.name in NO_RESUME and os.path.isdir(j.dir):
                    aside = "%s_unfinished_%s" % (
                        j.dir, datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
                    os.rename(j.dir, aside)
                    say("%s cannot be resumed: its unfinished run is now %s"
                        % (j.name, os.path.basename(aside)))
                env = dict(os.environ, PYTHONIOENCODING="utf-8", HF_HUB_OFFLINE="1",
                           TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
                env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
                j.slot = free.pop(0)
                env["CUDA_VISIBLE_DEVICES"] = j.slot
                j.log = open(os.path.join(log_dir, j.name + ".log"), "a", encoding="utf-8")
                command = j.command(extra)
                j.log.write("\n$ (GPU %s) %s\n" % (j.slot, " ".join(command)))
                j.log.flush()
                j.proc = subprocess.Popen(command, cwd=os.path.join(HERE, j.folder), env=env,
                                          stdout=j.log, stderr=subprocess.STDOUT,
                                          stdin=subprocess.DEVNULL,
                                          start_new_session=True)
                j.state, j.start = "running", time.time()
                running.append(j)
                say("started    %s on %s" % (j.name, "GPU " + j.slot))
            if not running:
                break
            time.sleep(poll)
            for j in [j for j in running if j.proc.poll() is not None]:
                running.remove(j)
                end(j, "SIGKILL")           # vLLM's own process, had the job left it behind
                j.log.close()
                free.append(j.slot)
                ok = j.proc.returncode == 0 and j.finished
                j.state = "done" if ok else "failed"
                say("%s %s after %.1f h%s" % (
                    "finished  " if ok else "FAILED    ", j.name,
                    (time.time() - j.start) / 3600,
                    "" if ok else ": see " + os.path.relpath(j.log.name, HERE)))
    finally:                                # Ctrl-C: stop the jobs this process started
        for j in running:
            end(j, "SIGTERM")
        for j in running:
            try:
                j.proc.wait(60)
            except subprocess.TimeoutExpired:
                pass
            end(j, "SIGKILL")
            j.proc.wait()
            j.log.close()
            say("stopped    %s (run the same command to go on)" % j.name)
    return jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", default=[], metavar="JOB",
                    help="baselines (ppdpp epo tom omega rl dat) or jobs (see --list); "
                         "what they need and is not finished runs too")
    ap.add_argument("--gpus", default="", help="e.g. 0,1 (default: all that are visible)")
    ap.add_argument("--jobs_per_gpu", type=int, default=1,
                    help="leave it at 1 with vLLM, which uses the whole GPU for one job. More "
                         "than 1 turns vLLM off; 2 can then pay off on an 80 GB card")
    ap.add_argument("--name", default="main", help="name of the runs")
    ap.add_argument("--limit", type=int, default=0,
                    help="first N scenarios only. Needs its own --name")
    ap.add_argument("--raw", action="store_true",
                    help="also SOTOPIA-Omega's Raw control: a second corpus and student")
    ap.add_argument("--expert_python", default="", metavar="PYTHON",
                    help="the Python that runs SOTOPIA-Omega's step 1 (vLLM, or transformers >= 5.6)")
    ap.add_argument("--list", action="store_true", help="show the jobs and stop")
    ap.add_argument("--dry_run", action="store_true", help="print the commands and stop")
    args = ap.parse_args()
    if args.limit and args.name == "main":
        raise SystemExit("--limit: give the trial its own --name, e.g. --name trial")
    if args.expert_python and not os.path.exists(args.expert_python):
        raise SystemExit("--expert_python: no such file: " + args.expert_python)
    jobs = choose(all_jobs(args.name, ("dsi", "raw") if args.raw else ("dsi",)), args.only)
    for j in jobs:
        if args.expert_python and j.script == "step1_generate.py":
            j.python = os.path.abspath(args.expert_python)
    if args.list or args.dry_run:
        for j in jobs:
            state = "finished" if j.finished else "unfinished" if os.path.isdir(j.dir) else "-"
            print("%-20s %-13s %s" % (j.name, state, ("needs " + ", ".join(j.needs))
                                      if j.needs else ""))
            if args.dry_run:
                print("    cd %s; python %s" % (j.folder, " ".join(j.command(
                    ["--limit", str(args.limit)] if args.limit else [])[2:])))
        return
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped"))   # stops the jobs too
    gpus = find_gpus(args.gpus)
    if not gpus:
        raise SystemExit("no GPU found. Give them by hand: --gpus 0,1")
    import download_models
    todo = [j for j in jobs if not j.finished]
    need = ["Qwen/Qwen3-8B"] * bool(todo) \
        + ["roberta-large"] * any(j.folder == "ppdpp" for j in todo) \
        + ["Qwen/Qwen3.5-9B"] * any(j.script == "step1_generate.py" for j in todo)
    gone = download_models.missing(need)
    if gone:
        raise SystemExit("not on this machine: %s. Run python download_models.py first."
                         % ", ".join(gone))
    if args.jobs_per_gpu > 1:
        os.environ["LLM_ENGINE"] = "transformers"
    print("%d jobs, GPUs %s" % (len(jobs), ", ".join(gpus)), flush=True)
    schedule(jobs, gpus * args.jobs_per_gpu,
             ["--limit", str(args.limit)] if args.limit else [],
             os.path.join(HERE, "run_logs", args.name))
    count = {}
    for j in jobs:
        count.setdefault(j.state, []).append(j.name)
    print("\n" + "\n".join("%s: %s" % (k, " ".join(v)) for k, v in sorted(count.items())))
    raise SystemExit(1 if "failed" in count else 0)


if __name__ == "__main__":
    main()
