"""Checks of localmodel.py (batched generation, random numbers, threads, model folders)
and of run_all.py (its commands, two jobs at a time).

    python test_parallel.py                     tiny random models, on the CPU: a minute
    python test_parallel.py --model Qwen/Qwen3-8B
                                                also: speed and memory of the real model
                                                through transformers on
                                                this GPU, one at a time against batched
"""
import argparse
import filecmp
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time

import run_all
from common import localmodel

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDERS = ["epo", "sotopia_tom", "sotopia_omega", "sotopia_rl", "dat"]
COUNT = [0, 0]


def check(what, ok):
    COUNT[0 if ok else 1] += 1
    print("%s  %s" % ("ok  " if ok else "FAIL", what))


def tiny(torch):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    return Qwen3ForCausalLM(Qwen3Config(
        vocab_size=97, hidden_size=48, intermediate_size=96, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=12,
        max_position_embeddings=512, eos_token_id=96, pad_token_id=0)).eval()


def warped(torch, logits, t, p, k):
    """The distribution transformers' own sampling draws from."""
    from transformers import TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper
    s = TemperatureLogitsWarper(t)(None, logits.clone())
    if k:
        s = TopKLogitsWarper(k)(None, s)
    if p < 1:
        s = TopPLogitsWarper(p)(None, s)
    return torch.softmax(s.double(), -1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="", help="also time this local model")
    args = ap.parse_args()
    import torch
    model = tiny(torch)
    Row = localmodel.Row
    stop = [96]
    g = torch.Generator().manual_seed(1)
    prompts = [torch.randint(1, 96, (n,), generator=g).tolist() for n in (3, 17, 9, 31, 5, 24)]

    def run(rows, with_model=model):
        with torch.no_grad():
            return localmodel.generate(torch, with_model, rows, 0)

    check("every folder has the same localmodel.py", all(
        filecmp.cmp(os.path.join(HERE, "common", "localmodel.py"),
                    os.path.join(HERE, f, "localmodel.py"), shallow=False) for f in FOLDERS))

    # ---- greedy
    def plain(ids, n):
        x = torch.tensor([ids])
        with torch.no_grad():
            o = model.generate(input_ids=x, attention_mask=torch.ones_like(x),
                               do_sample=False, max_new_tokens=n, pad_token_id=0,
                               eos_token_id=stop)
        return o[0, len(ids):].tolist()
    limits = [12, 5, 12, 1, 9, 12]
    rows = [Row(i, n, 0, 1, 0, stop, 0) for i, n in zip(prompts, limits)]
    check("a greedy batch of prompts of different lengths and limits = each one alone, by "
          "transformers' generate", run(rows) == [plain(i, n) for i, n in zip(prompts, limits)])

    try:
        from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    except ImportError:
        print("skip  Qwen3.5: this transformers does not have it")
    else:
        torch.manual_seed(0)
        new = Qwen3_5ForCausalLM(Qwen3_5TextConfig(
            vocab_size=97, hidden_size=48, intermediate_size=96, num_hidden_layers=4,
            num_attention_heads=4, num_key_value_heads=2, head_dim=12,
            max_position_embeddings=512, eos_token_id=96, pad_token_id=0)).eval()
        rows = [Row(i, 12, t, 0.95, 0, stop, 7) for i in prompts for t in (0, 1.0)]
        check("Qwen3.5 (linear attention): a batch = each one alone",
              run(rows, new) == [run([r], new)[0] for r in rows])

    # ---- sampling
    settings = [(0.8, 0.95, 20), (1.0, 1.0, 0), (0.7, 0.5, 0), (1.3, 1.0, 5), (0, 1.0, 0),
                (0.6, 0.9, 50)]
    def sampled(which):
        return [Row(prompts[i], 12, *settings[i], stop, 100 + i) for i in which]
    every = run(sampled(range(6)))
    check("a sampled reply does not depend on what else is in the batch",
          every == [run(sampled([i]))[0] for i in range(6)]
          and every[::-1] == run(sampled(range(5, -1, -1))))
    again = [Row(prompts[0], 12, 1.0, 1.0, 0, stop, s) for s in range(8)]
    check("different seeds give different replies", len({tuple(o) for o in run(again)}) > 5)
    n, worst = 20000, 0.0
    logits = torch.randn(97, generator=g) * 2
    for t, p, k in [(0.8, 0.95, 20), (1.0, 1.0, 0), (0.7, 0.5, 0), (1.3, 1.0, 5)]:
        want = warped(torch, logits[None], t, p, k)[0]
        choose = localmodel._Choose(torch, [Row([1], 1, t, p, k, stop, s) for s in range(n)],
                                    "cpu")
        got = torch.bincount(choose(None, logits.expand(n, -1)).argmax(-1), minlength=97) / n
        check("temperature %g, top-p %g, top-k %d: only tokens transformers would allow"
              % (t, p, k), bool((got[want == 0] == 0).all()))
        worst = max(worst, float((got - want).abs().max()))
    check("... and with its probabilities (%d draws, largest gap %.4f)" % (n, worst),
          worst < 0.015)

    # ---- stop tokens
    first = plain(prompts[1], 8)
    out = run([Row(prompts[1], 8, 0, 1, 0, [first[2]], 0)])[0]
    check("a reply ends at its stop token, which is kept",
          out == first[:first.index(first[2]) + 1])

    # ---- prefixes and hidden states
    embed = model.get_input_embeddings()
    other = [7, 8, 9]
    with torch.no_grad():
        z = embed(torch.tensor(other))
    mixed = run([Row(prompts[0], 8, 0, 1, 0, stop, 0, z, 1), Row(prompts[3], 8, 0, 1, 0, stop, 0),
                 Row(prompts[2], 8, 0, 1, 0, stop, 0, z, 0)])
    p0 = prompts[0]
    check("a prefix of embeddings = the same tokens in the prompt, beside rows without one",
          mixed == [plain(p0[:1] + other + p0[1:], 8), plain(prompts[3], 8),
                    plain(other + prompts[2], 8)])
    with torch.no_grad():
        got = localmodel.last_states(torch, model, [Row(i, 0, 0, 1, 0, (), 0) for i in prompts], 0)
        want = [model(input_ids=torch.tensor([i]), output_hidden_states=True)
                .hidden_states[-1][0, -1] for i in prompts]
    check("hidden states read in a batch = read one at a time",
          all(torch.allclose(a, b, atol=1e-4) for a, b in zip(got, want)))

    # ---- the queue
    def meetings(workers, log=None):
        engine = localmodel.Engine(torch, 0, threading.Lock())
        result, order = {}, []
        def play(job):
            said = list(prompts[job % 6])
            for turn in range(4):
                r = localmodel.rows_for(said, 2, 6 + job % 2, 0.9, 0.95, 20, stop)
                a, b = engine.submit(r, model, "x" if job % 3 else "y")
                said += a + b
            return said
        def done(job, said):
            order.append(job)
            result[job] = said
        localmodel.run_jobs(list(range(24)), play, workers, done, localmodel.seed_thread)
        return result, order, engine
    one, _, e1 = meetings(1)
    many, order, e2 = meetings(12)
    check("24 meetings at a time of 12 = one at a time, word for word", one == many)
    check("results come in the order of the jobs", order == list(range(24)))
    check("requests were batched: %d sequences in %d batches (one at a time: %d)"
          % (e2.sequences, e2.batches, e1.batches), e2.batches * 2 < e1.batches)

    def failing(job):
        if job == 3:
            raise ValueError("job 3")
        for _ in range(50):
            e2.submit([Row(prompts[0], 2, 0, 1, 0, stop, 0)], model)
    start = time.time()
    try:
        localmodel.run_jobs(list(range(8)), failing, 4, lambda *_: None)
        raised = False
    except (ValueError, RuntimeError) as e:
        raised = "job 3" in str(e)
    check("an error in one meeting stops the run and is the one reported (%.1f s)"
          % (time.time() - start), raised)
    check("... and the next run works", meetings(6)[0] == one)

    class Small:                            # a model that fits 5 sequences
        def __getattr__(self, name):
            return getattr(model, name)
        def generate(self, **kw):
            if len(kw["attention_mask"]) > 5:
                raise torch.cuda.OutOfMemoryError("simulated")
            return model.generate(**kw)
    said = []
    e3 = localmodel.Engine(torch, 0, threading.Lock(), said.append)
    rows = [Row(prompts[i % 6], 6, 0.9, 1, 0, stop, i) for i in range(24)]
    check("out of memory: the batch is halved until it fits, same replies",
          e3.submit(rows, Small()) == run(rows) and e3.max_rows <= 5 and said)

    # ---- finding models
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "Qwen3-8B"))
        open(os.path.join(d, "Qwen3-8B", "config.json"), "w").close()
        keep = os.environ.get("MODELS_DIR")
        os.environ["MODELS_DIR"] = d
        check("Qwen/Qwen3-8B is found in MODELS_DIR",
              localmodel.find("Qwen/Qwen3-8B") == os.path.join(d, "Qwen3-8B"))
        from transformers import AutoModelForCausalLM, AutoTokenizer
        try:
            localmodel.load(AutoTokenizer, "nobody/no-such-model")
            stopped = False
        except SystemExit as e:
            stopped = "download_models.py" in str(e)
        check("a model that is not there stops the run instead of being downloaded", stopped)
        snap = os.path.join(d, "hf_cache", "hub", "models--Qwen--Qwen3.5-9B", "snapshots", "a1")
        os.makedirs(snap)
        with open(os.path.join(snap, "config.json"), "w") as f:
            json.dump({"model_type": "qwen3_5"}, f)
        homes = {k: os.environ.pop(k) for k in ("HF_HOME", "HF_HUB_CACHE") if k in os.environ}
        os.environ["HF_HOME"] = os.path.join(d, "hf_cache")
        check("Qwen/Qwen3.5-9B is found in a Hugging Face cache",
              localmodel.find("Qwen/Qwen3.5-9B") == snap)
        import transformers
        real = transformers.__version__
        try:
            transformers.__version__ = "5.5.0"
            localmodel.load(AutoModelForCausalLM, "Qwen/Qwen3.5-9B")
            stopped = False
        except SystemExit as e:
            stopped = "needs transformers 5.6" in str(e) and "vLLM" in str(e)
        finally:
            transformers.__version__ = real
            del os.environ["HF_HOME"]
            os.environ.update(homes)
        check("Qwen3.5 with a transformers that loads it wrongly stops the run", stopped)
        from transformers import AutoModelForCausalLM
        bad = os.path.join(d, "bad")
        model.save_pretrained(bad)
        from safetensors.torch import load_file, save_file
        weights = os.path.join(bad, "model.safetensors")
        save_file({"x." + k: v for k, v in load_file(weights).items()}, weights,
                  metadata={"format": "pt"})
        try:
            localmodel.load(AutoModelForCausalLM, bad)
            stopped = False
        except SystemExit as e:
            stopped = "would be random" in str(e)
        check("a model whose weights do not fit stops the run instead of being random",
              stopped)
        if keep is None:
            del os.environ["MODELS_DIR"]
        else:
            os.environ["MODELS_DIR"] = keep

    check_run_all()
    if args.model:
        time_model(torch, args.model)
    print("\n%d checks passed, %d failed" % tuple(COUNT))
    raise SystemExit(1 if COUNT[1] else 0)


PARSE_ONLY = """
import argparse, os, runpy, sys
def parse(self, *a, _real=argparse.ArgumentParser.parse_args, **k):
    _real(self, *a, **k)
    print("PARSED")
    os._exit(0)
argparse.ArgumentParser.parse_args = parse
sys.stdout.reconfigure(line_buffering=True)
sys.argv = sys.argv[1:]
sys.path.insert(0, os.getcwd())
runpy.run_path(sys.argv[0], run_name="__main__")
"""
FAKE = """
import json, os, sys, time
out, log, fail = sys.argv[-3:]
def note(text):
    os.makedirs(log, exist_ok=True)
    with open(os.path.join(log, "%020d %s" % (time.time_ns(), text)), "w"):
        pass
note("start %s %s" % (os.path.basename(out), os.environ["CUDA_VISIBLE_DEVICES"]))
time.sleep(1.0)
note("end %s" % os.path.basename(out))
if fail == "fail":
    raise SystemExit(3)
os.makedirs(out, exist_ok=True)
open(os.path.join(out, "results.json"), "w").close()
"""


def check_run_all():
    jobs = run_all.all_jobs("parse_only", ("dsi", "raw"))
    bad = []
    for j in jobs:
        command = [sys.executable, "-c", PARSE_ONLY] + j.command(["--limit", "5"])[2:]
        done = subprocess.run(command, cwd=os.path.join(HERE, j.folder), text=True,
                              capture_output=True, encoding="utf-8", errors="replace")
        if "PARSED" not in done.stdout:
            bad.append("%s: %s" % (j.name, done.stderr.strip().splitlines()[-1:]))
    check("run_all: every step accepts its command (%d commands) %s" % (len(jobs), bad), not bad)
    names = {j.name for j in jobs}
    check("run_all: job names are unique and every need exists; no two jobs share a folder",
          len(names) == len(jobs) == len({j.dir for j in jobs})
          and all(d in names for j in jobs for d in j.needs))

    with tempfile.TemporaryDirectory() as d:
        log = os.path.join(d, "order")

        def events():
            return [x.split()[1:] for x in sorted(os.listdir(log))]

        class Fake(run_all.Job):
            fail = ""
            dir = property(lambda self: os.path.join(d, self.name))
            def command(self, extra):
                return [sys.executable, "-c", FAKE, self.dir, log, self.fail or "-"]
        def make(**fail):
            js = [Fake(n, ".", "x.py", needs=needs) for n, needs in
                  [("a1", []), ("a2", ["a1"]), ("a3", ["a2"]), ("b1", []), ("b2", ["b1"]),
                   ("c", []), ("e", [])]]
            for j in js:
                j.fail = fail.get(j.name, "")
            return js
        js = run_all.schedule(make(b1="fail"), ["0", "1"], [], os.path.join(d, "logs"), 0.05)
        state = {j.name: j.state for j in js}
        lines = events()
        busy, most, two = {}, 0, False
        for x in lines:
            if x[0] == "start":
                two |= x[2] in busy.values()
                busy[x[1]] = x[2]
            else:
                busy.pop(x[1])
            most = max(most, len(busy))
        check("run_all: two jobs at a time, never two on one GPU", most == 2 and not two)
        order = [x[1] for x in lines if x[0] == "start"]
        ends = [tuple(x[:2]) for x in lines]
        check("run_all: a job starts after the one it needs",
              ends.index(("end", "a1")) < ends.index(("start", "a2"))
              and ends.index(("end", "a2")) < ends.index(("start", "a3")))
        check("run_all: a failed job stops only what needs it",
              state == dict(a1="done", a2="done", a3="done", b1="failed", b2="left out",
                            c="done", e="done") and "b2" not in order)
        shutil.rmtree(log)
        js = run_all.schedule(make(), ["0", "1"], [], os.path.join(d, "logs"), 0.05)
        check("run_all: started again, it runs only what is not finished",
              {x[1] for x in events()} == {"b1", "b2"}
              and all(j.state == "done" for j in js))


def time_model(torch, spec):
    from common import llm as llm_mod
    print("\nloading %s from %s" % (spec, localmodel.find(spec)))
    llm = llm_mod.make_llm(spec, weights=True)          # vLLM: test_vllm.py --model
    filler = "The committee reviewed the proposal and noted several open questions. "
    asks = [[{"role": "user", "content": filler * (40 + 10 * (i % 5))
              + "\nSummarise point %d in two or three sentences." % i}] for i in range(32)]
    kw = dict(max_tokens=160, temperature=0.8, top_p=0.95, top_k=20)
    llm.chat(asks[0], **dict(kw, max_tokens=4))                 # warm-up
    def timed(workers, jobs):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        replies = []
        t = time.time()
        localmodel.run_jobs(jobs, lambda i: llm.chat(asks[i], **kw)[0], workers,
                            lambda i, r: replies.append(r), localmodel.seed_thread)
        each = (time.time() - t) / len(jobs)
        peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0
        print("%2d at a time: %6.2f s per reply, peak GPU memory %.1f GB"
              % (workers, each, peak))
        return each, replies
    slow, _ = timed(1, list(range(6)))
    best = slow
    for w in (8, 16, 32):
        each, replies = timed(w, list(range(32)))
        best = min(best, each)
    print("fastest batch: %.1f times the speed of one at a time" % (slow / best))
    print("a reply from the batch of 32: %r" % replies[0][:200])


if __name__ == "__main__":
    main()
