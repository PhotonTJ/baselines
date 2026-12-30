"""Where a run keeps its files, and the helpers that write them.

Every run of every step gets its own folder:

    sotopia_omega/runs/<step>/<run_name>/
        config.json            every hyperparameter, the dataset, the command line
        log.txt                everything printed
        results.json           the numbers
        conversations.json     every meeting, turn by turn
        *.png                  plots
        (+ whatever else the step writes: checkpoints, training logs, ...)

Meetings are appended to conversations.partial.jsonl as they finish, so a run that dies
can be restarted with the same --run_name and picks up where it stopped; the partial file
becomes conversations.json when the step completes.
"""
import datetime
import hashlib
import json
import os
import random
import sys
import threading

import data
import localmodel


def set_seed(seed):
    """Seed the calling thread's model replies (localmodel.py) and, in the main thread,
    the global generators. A meeting played in a worker thread leaves those alone: they
    belong to every thread."""
    localmodel.seed_thread(seed)
    if threading.current_thread() is not threading.main_thread():
        return
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed % (2 ** 32))
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def episode_seed(seed, *parts):
    """A stable per-meeting seed, so a meeting replays the same whatever ran before it."""
    key = "|".join([str(seed)] + [str(p) for p in parts]).encode()
    return int(hashlib.sha256(key).hexdigest()[:8], 16)


class Run:
    def __init__(self, baseline_dir, step, name, config, resume_ok=True):
        self.step = step
        self.name = name or datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.dir = os.path.join(baseline_dir, "runs", step, self.name)
        if os.path.exists(os.path.join(self.dir, "results.json")):
            raise SystemExit("%s already holds a finished run. Pick another --run_name "
                             "(or delete that folder)." % self.dir)
        self.resumed = os.path.isdir(self.dir) and bool(os.listdir(self.dir))
        if self.resumed and not resume_ok:
            raise SystemExit("%s already exists; pick another --run_name." % self.dir)
        os.makedirs(self.dir, exist_ok=True)
        self.config = dict(config)
        meta = {"step": step, "run_name": self.name,
                "started": datetime.datetime.now().isoformat(timespec="seconds"),
                "command": " ".join(sys.argv),
                "dataset": data.DATASET,
                "dataset_sha256": data.fingerprint(),
                "split_sha256": _file_sha(data.SPLIT_FILE),
                "config": self.config}
        if self.resumed and os.path.exists(self.path("config.json")):
            with open(self.path("config.json"), encoding="utf-8") as f:
                old = json.load(f)
            if not same_dataset(self.dir):
                raise SystemExit("cannot resume %s: it was started on another version of the "
                                 "dataset. Pick another --run_name." % self.dir)
            changed = {k: (old["config"].get(k), v) for k, v in self.config.items()
                       if old["config"].get(k) != v and k not in ("run_name", "workers")}
            if changed:
                raise SystemExit("cannot resume %s: these settings differ from the run "
                                 "already there: %s" % (self.dir, changed))
            self.log("resuming %s" % self.dir)
        else:
            self.save_json("config.json", meta)
        localmodel.LOG = self.log           # which engine generates belongs in the log

    def path(self, name):
        return os.path.join(self.dir, name)

    def log(self, msg=""):
        try:
            print(msg, flush=True)
        except UnicodeEncodeError:              # a console that is not UTF-8 (Windows)
            print(str(msg).encode("ascii", "replace").decode(), flush=True)
        with open(self.path("log.txt"), "a", encoding="utf-8") as f:
            f.write(str(msg) + "\n")

    def save_json(self, name, obj):
        if name == "results.json" and isinstance(obj, dict) and localmodel.GENERATED_BY:
            obj = dict(obj, generated_by=list(localmodel.GENERATED_BY))
        os.makedirs(os.path.dirname(self.path(name)), exist_ok=True)
        tmp = self.path(name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=1, ensure_ascii=False)
        os.replace(tmp, self.path(name))

    def load_json(self, name):
        with open(self.path(name), encoding="utf-8") as f:
            return json.load(f)


def _file_sha(path):
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


class Conversations:
    """Append-as-you-go store of meeting records, finalised into one JSON file."""

    def __init__(self, run, name="conversations"):
        self.run = run
        self.partial = run.path(name + ".partial.jsonl")
        os.makedirs(os.path.dirname(self.partial), exist_ok=True)
        self.final = name + ".json"
        self.records = []
        if os.path.exists(self.partial):
            with open(self.partial, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        self.records.append(json.loads(line))
                    except ValueError:
                        break               # a torn last line from a killed run

    def keys(self, field="key"):
        return {r.get(field) for r in self.records}

    def keep(self, wanted):
        """Drop every stored record for which wanted(record) is false (used when a run
        resumes from a checkpoint older than the last meeting it wrote)."""
        self.records = [r for r in self.records if wanted(r)]
        with open(self.partial, "w", encoding="utf-8") as f:
            for r in self.records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def add(self, record):
        self.records.append(record)
        with open(self.partial, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def finalise(self):
        self.run.save_json(self.final, self.records)
        if os.path.exists(self.partial):
            os.remove(self.partial)
        return self.records


def same_dataset(run_dir):
    """Was this run made on the dataset now in data/? (A folder without config.json was not
    written by a step and is not judged.)"""
    path = os.path.join(run_dir, "config.json")
    if not os.path.exists(path):
        return True
    with open(path, encoding="utf-8") as f:
        return json.load(f).get("dataset_sha256") == data.fingerprint()


def find_run(baseline_dir, step, name="latest", needs="results.json"):
    """The folder of a finished run of `step`. name="latest" picks the newest one made on
    the dataset now in data/; a run made on another version of it is refused."""
    root = os.path.join(baseline_dir, "runs", step)
    if name != "latest":
        path = name if os.path.isdir(name) else os.path.join(root, name)
        if not os.path.exists(os.path.join(path, needs)):
            raise SystemExit("%s has no %s - is that run finished?" % (path, needs))
        if not same_dataset(path):
            raise SystemExit("%s was made on another version of the dataset - run that step "
                             "again" % path)
        return path
    done = [os.path.join(root, d) for d in (os.listdir(root) if os.path.isdir(root) else [])
            if os.path.exists(os.path.join(root, d, needs))
            and same_dataset(os.path.join(root, d))]
    if not done:
        raise SystemExit("no finished run of %s on this dataset found under %s - run that step first"
                         % (step, root))
    return max(done, key=lambda d: os.path.getmtime(os.path.join(d, needs)))


# ---------------------------------------------------------------- plots
def _plt():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        return None


def moving_average(values, window):
    out, total, queue = [], 0.0, []
    for v in values:
        queue.append(v)
        total += v
        if len(queue) > window:
            total -= queue.pop(0)
        out.append(total / len(queue))
    return out


def plot_lines(path, title, xlabel, ylabel, series):
    """series: {label: (xs, ys)}. Skipped quietly if matplotlib is not installed."""
    plt = _plt()
    if plt is None or not series:
        return False
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for label, (xs, ys) in series.items():
        ax.plot(xs, ys, label=label, linewidth=1.6,
                marker="o" if len(xs) <= 30 else None, markersize=3)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    if len(series) > 1:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def plot_bars(path, title, ylabel, labels, groups):
    """groups: {legend label: [value per label]}."""
    plt = _plt()
    if plt is None or not labels:
        return False
    fig, ax = plt.subplots(figsize=(max(6, 0.8 * len(labels) + 2), 4.2))
    width = 0.8 / max(1, len(groups))
    for i, (name, values) in enumerate(groups.items()):
        xs = [j + i * width for j in range(len(labels))]
        ax.bar(xs, [v or 0 for v in values], width=width, label=name)
    ax.set_xticks([j + 0.4 - width / 2 for j in range(len(labels))])
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)
    if len(groups) > 1:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def plot_matrix(path, title, labels, matrix, xlabel="predicted", ylabel="true"):
    plt = _plt()
    if plt is None:
        return False
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_yticklabels(labels)
    top = max((max(r) for r in matrix), default=0) or 1
    for i, r in enumerate(matrix):
        for j, v in enumerate(r):
            ax.text(j, i, str(v), ha="center", va="center",
                    color="white" if v > top / 2 else "black")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True
