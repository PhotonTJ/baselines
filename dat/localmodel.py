"""Local models: where their folders are, and how several meetings share one GPU.

The same file is in common/ and in every baseline's folder.

WHERE THE MODELS ARE. `python download_models.py`, in the folder above the baselines, puts
them there; the steps never download. A Hugging Face id such as
"Qwen/Qwen3-8B" is looked up, by its last part, in MODELS_DIR (environment variable;
default below). The id stays the model's name everywhere else (config.json, checkpoints),
so a checkpoint can be moved to a machine that keeps its models elsewhere. A model that is
not there is looked for in the Hugging Face cache; if it is not there either, the run stops.

BATCHED GENERATION. Meetings are played in threads (--workers). Each thread asks for one
reply at a time; an `Engine` collects what the threads ask for and generates it in one
padded batch. One Engine owns one model, so a model shared by two roles (a LoRA adapter on
the dialogue model) has one queue, and a batch never mixes adapter on and adapter off.

vLLM. If the vllm package is installed and there is a GPU, vLLM generates instead: the same
prompts, token limits, stop tokens and sampling settings, but every reply joins and leaves
the running batch on its own, and the part of a prompt that was read before is not read
again. Steps that train a language model keep transformers (they need its weights); DAT uses
both, the weights for the planner's state and vLLM for the replies, if both fit. If there is
too little memory for vLLM, transformers generates. The run's log.txt and results.json
("generated_by") say which one it was.

EACH REPLY HAS ITS OWN RANDOM NUMBERS. They come from the meeting's seed and the number of
the call within the meeting, not from a global generator. So a reply does not depend on
what else was in its batch or on --workers, up to the rounding that padding causes in
bfloat16. Temperature, top-k and top-p are applied in transformers' order. vLLM gets the
same seeds but draws differently, so it writes other samples of the same distribution.

SETTINGS (environment variables)
    MODELS_DIR   folder that holds the model folders; several, separated by os.pathsep
    GEN_BATCH    most sequences generated at once, default 32. 64 suits an 80 GB card.
                 If memory runs out the batch is halved and tried again.
    LLM_ENGINE   "vllm" (stop if it cannot be used) or "transformers" (never use vLLM).
                 Default: vLLM where it can be used
    VLLM_MAX_LEN       longest prompt + reply in tokens, default 16384
    VLLM_RESERVE_GB    GPU memory left free for everything else; the steps know what they need
"""
import atexit
import collections
import concurrent.futures
import contextlib
import hashlib
import importlib.util
import json
import os
import random
import re
import signal
import sys
import threading
import time

DEFAULT_MODELS_DIR = "/workspace/models"
AUTO_WORKERS = 32
LOG = print                          # runlog.Run points this at the run's log
GENERATED_BY = []                    # what wrote this run's text, for results.json
NEEDS = {"qwen3_5": (5, 6)}          # model type -> first transformers that loads it right


# ------------------------------------------------------------------ finding a model
def find(spec):
    """The folder of a model, or `spec` itself if no folder is found."""
    if os.path.isdir(spec):
        return spec
    name = spec.rstrip("/").split("/")[-1]
    names = [name, name.lower().replace("-", "_").replace(".", "_")]
    roots = os.environ.get("MODELS_DIR", DEFAULT_MODELS_DIR).split(os.pathsep)
    for root in roots:
        for n in names:
            if os.path.exists(os.path.join(root, n, "config.json")):
                return os.path.join(root, n)
    # what huggingface_hub downloaded earlier, wherever HF_HOME points now
    caches = [os.environ.get("HF_HUB_CACHE", "")]
    for home in [os.environ.get("HF_HOME", ""), os.path.expanduser("~/.cache/huggingface")] \
            + [os.path.join(root, "hf_cache") for root in roots]:
        caches += [os.path.join(home, "hub"), home] if home else []
    for cache in caches:
        shots = os.path.join(cache, "models--" + spec.replace("/", "--"), "snapshots")
        have = [os.path.join(shots, s) for s in (os.listdir(shots)
                if cache and os.path.isdir(shots) else [])]
        have = [s for s in have if os.path.exists(os.path.join(s, "config.json"))]
        if have:
            return max(have, key=os.path.getmtime)
    return spec


def _check_version(spec, path):
    """Stop before an older transformers fails on a model, or loads it wrongly: 5.4 and 5.5
    leave every weight of Qwen3.5's text model random and only print a warning."""
    import transformers
    try:
        with open(os.path.join(path, "config.json"), encoding="utf-8") as f:
            kind = json.load(f).get("model_type", "")
    except (OSError, ValueError):
        return
    have = tuple(int(x) for x in re.findall(r"\d+", transformers.__version__)[:2])
    for prefix, need in NEEDS.items():
        if kind.startswith(prefix) and have < need:
            raise SystemExit("%s through transformers needs transformers %d.%d or newer; this "
                             "Python has %s. Through vLLM it works with what "
                             "requirements-vllm.txt installs. README.md: 'The Qwen3.5 expert'."
                             % ((spec,) + need + (transformers.__version__,)))


def load(cls, spec, **kw):
    """cls.from_pretrained for a model, tokenizer or encoder that is already on disk."""
    path = find(spec)
    tokenizer = "Tokenizer" in cls.__name__
    if not tokenizer:
        _check_version(spec, path)
    try:
        if tokenizer:
            got = cls.from_pretrained(path, local_files_only=True, **kw)
            # its first call may reset truncation: not safe from several threads at once
            got("a", add_special_tokens=False)
            return got
        got, info = cls.from_pretrained(path, local_files_only=True,
                                        output_loading_info=True, **kw)
    except OSError as e:
        if os.path.isdir(path):
            raise
        raise SystemExit("%s is neither in MODELS_DIR (%s) nor in the Hugging Face cache, "
                         "and the steps do not download. Run python download_models.py in "
                         "new_baselines/, set MODELS_DIR, or give the model's folder. (%s)"
                         % (spec, os.environ.get("MODELS_DIR", DEFAULT_MODELS_DIR),
                            str(e).splitlines()[0]))
    missing, total = len(info["missing_keys"]), len(list(got.parameters()))
    if missing * 10 > total:                # a new pooler or head is normal, this is not
        raise SystemExit("%s: %d of %d weights were not found in %s and would be random"
                         % (spec, missing, total, path))
    return got


def placement(device_map):
    """"one" (default): the whole model on the first visible GPU, or the CPU if there is
    none. transformers' "auto" would split it over both GPUs, which is slower."""
    if device_map != "one":
        return device_map
    import torch
    return {"": 0} if torch.cuda.is_available() else None


# ------------------------------------------------------------------ random numbers
_local = threading.local()


def seed_thread(seed):
    """Start the calling thread's stream of reply seeds."""
    _local.seed, _local.calls = seed, 0


def next_seed():
    if getattr(_local, "seed", None) is None:
        return random.getrandbits(62)
    _local.calls += 1
    text = "%s|%d" % (_local.seed, _local.calls)
    return int(hashlib.sha256(text.encode()).hexdigest()[:15], 16)


# ------------------------------------------------------------------ running jobs
_abort = threading.Event()
_playing = 0                        # threads inside a job: how many requests can still come
_playing_lock = threading.Lock()


def engines(model):
    """The queues that batch the requests of several threads for this model (or for the one
    behind it)."""
    behind = (model, getattr(model, "hf", None), getattr(model, "backend", None),
              getattr(model, "student", None))
    return [e for m in behind for e in (getattr(m, "vllm", None), getattr(m, "engine", None))
            if e is not None]


def workers(asked, *models):
    """--workers, or by default 32 for a model in this process, more if vLLM runs it, and 1
    otherwise."""
    if asked > 0:
        return asked
    return max([e.workers for m in models for e in engines(m)], default=1)


def run_jobs(jobs, play, n_workers, on_done, seed=None):
    """play(job) for every job; on_done(job, result) in the main thread and in the order of
    `jobs`, so the files a run writes do not depend on which meeting finished first.
    seed(job) is called in the thread that plays the job, just before it."""
    def one(job):
        global _playing
        with _playing_lock:
            _playing += 1
        try:
            if seed is not None:
                seed(job)
            return play(job)
        finally:
            with _playing_lock:
                _playing -= 1

    if n_workers <= 1:
        for job in jobs:
            on_done(job, one(job))
        return
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=n_workers)
    try:
        waiting = collections.deque((job, pool.submit(one, job)) for job in jobs)
        while waiting:
            job, future = waiting.popleft()
            on_done(job, future.result())
    except BaseException:
        _abort.set()                # meetings still running stop at their next model call
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        _abort.clear()


# ------------------------------------------------------------------ one batch
class Row:
    """One sequence to generate, or (max_tokens 0) to read the last hidden state of."""

    def __init__(self, ids, max_tokens, temperature, top_p, top_k, stop_ids, seed,
                 prefix=None, prefix_at=0):
        self.ids, self.max_tokens = list(ids), int(max_tokens)
        self.temperature = float(temperature or 0.0)
        self.top_p = 1.0 if top_p is None else float(top_p)
        self.top_k = int(top_k or 0)
        self.stop_ids = tuple(sorted(stop_ids))
        self.seed = seed
        self.prefix, self.prefix_at = prefix, prefix_at     # embeddings put into the prompt

    def __len__(self):
        return len(self.ids) + (0 if self.prefix is None else self.prefix.shape[0])


class _Choose:
    """A logits processor that picks every row's next token itself, with that row's own
    settings and random numbers, and leaves only that token possible."""

    def __init__(self, torch, rows, device):
        self.torch, self.step = torch, 0
        self.limit = torch.tensor([r.max_tokens for r in rows], device=device)
        self.stop = rows[0].stop_ids[0]
        # rows with nothing to cut off need no sorting; a row's way of drawing must not
        # depend on the rows beside it, so the two kinds are always drawn separately
        hot = [i for i, r in enumerate(rows) if r.temperature > 0]
        free = [i for i in hot if rows[i].top_k <= 0 and rows[i].top_p >= 1]
        cut = [i for i in hot if i not in set(free)]
        self.groups = [self._group(rows, index, device, index is cut)
                       for index in (free, cut) if index]

    def _group(self, rows, index, device, cut):
        torch = self.torch
        rows = [rows[i] for i in index]
        u = torch.zeros(len(rows), max(r.max_tokens for r in rows), dtype=torch.float64)
        for i, r in enumerate(rows):
            g = torch.Generator().manual_seed(r.seed)
            u[i, :r.max_tokens] = torch.rand(r.max_tokens, generator=g, dtype=torch.float64)
        column = lambda xs, dtype: torch.tensor([[x] for x in xs], device=device, dtype=dtype)
        return (torch.tensor(index, device=device), u.to(device),
                column([r.temperature for r in rows], torch.float32),
                [r.top_k for r in rows] if cut else None,
                column([r.top_p for r in rows], torch.float64))

    def _sample(self, logits, u, temperature, top_k, top_p):
        torch = self.torch
        vocab = logits.shape[-1]
        logits, idx = logits / temperature, None
        if top_k is not None:
            k = torch.tensor([[min(x, vocab) if x > 0 else vocab] for x in top_k],
                             device=logits.device)
            logits, idx = torch.topk(logits, int(k.max()), dim=-1)      # descending
            rank = torch.arange(logits.shape[-1], device=logits.device)
            logits = logits.masked_fill(rank >= k, float("-inf"))
        probs = torch.softmax(logits.double(), dim=-1)
        if idx is not None:
            before = probs.cumsum(-1) - probs               # mass of the likelier tokens
            cut = (before >= top_p) & (top_p < 1)
            cut[:, 0] = False
            probs = probs.masked_fill(cut, 0.0)
        cum = probs.cumsum(-1)
        at = min(self.step, u.shape[1] - 1)
        pick = (cum <= u[:, at:at + 1] * cum[:, -1:]).sum(-1, keepdim=True)
        pick = pick.clamp(max=cum.shape[-1] - 1)
        return (pick if idx is None else idx.gather(1, pick)).squeeze(1)

    def __call__(self, input_ids, scores):
        torch = self.torch
        logits = scores.float()
        token = logits.argmax(-1)
        for index, *settings in self.groups:
            token[index] = self._sample(logits[index], *settings)
        token = token.masked_fill(self.limit <= self.step, self.stop)
        self.step += 1
        return torch.full_like(scores, float("-inf")).scatter(1, token.unsqueeze(1), 0.0)


def generate(torch, model, rows, pad_id):
    """-> for every row the new token ids, up to and including its stop token. The rows of
    one batch must have the same stop tokens."""
    stops = rows[0].stop_ids
    assert all(r.stop_ids == stops for r in rows)
    from transformers import LogitsProcessorList
    embed = model.get_input_embeddings()
    device = embed.weight.device
    width = max(len(r) for r in rows)
    ids, mask = [], []
    for r in rows:                                          # padding goes on the left
        gap = width - len(r)
        n = len(r) - len(r.ids)
        ids.append([pad_id] * gap + r.ids[:r.prefix_at] + [pad_id] * n + r.ids[r.prefix_at:])
        mask.append([0] * gap + [1] * len(r))
    x = torch.tensor(ids, device=device)
    inputs = {"attention_mask": torch.tensor(mask, device=device)}
    if any(r.prefix is not None for r in rows):
        e = embed(x).clone()
        for i, r in enumerate(rows):
            if r.prefix is not None:
                at = width - len(r) + r.prefix_at
                e[i, at:at + r.prefix.shape[0]] = r.prefix.to(device=e.device, dtype=e.dtype)
        inputs["inputs_embeds"] = e
    else:
        inputs["input_ids"] = x
    out = model.generate(
        **inputs, max_new_tokens=max(r.max_tokens for r in rows), do_sample=False,
        temperature=1.0, top_p=1.0, top_k=50,               # the neutral values: not used
        num_return_sequences=1, pad_token_id=pad_id, eos_token_id=list(stops),
        logits_processor=LogitsProcessorList([_Choose(torch, rows, device)]))
    if "input_ids" in inputs:
        out = out[:, width:]                                # else only new tokens come back
    result = []
    for r, o in zip(rows, out.tolist()):
        o = o[:r.max_tokens]
        end = next((i for i, t in enumerate(o) if t in stops), None)
        result.append(o if end is None else o[:end + 1])
    return result


def last_states(torch, model, rows, pad_id):
    """-> for every row the last layer's hidden state at its last token (float32, CPU)."""
    device = model.get_input_embeddings().weight.device
    width = max(len(r) for r in rows)
    x = torch.tensor([[pad_id] * (width - len(r)) + r.ids for r in rows], device=device)
    mask = torch.tensor([[0] * (width - len(r)) + [1] * len(r) for r in rows], device=device)
    out = model.base_model(input_ids=x, attention_mask=mask, use_cache=False,
                           position_ids=(mask.cumsum(-1) - 1).clamp(min=0))
    return list(out.last_hidden_state[:, -1].float().cpu())


# ------------------------------------------------------------------ the queue
class _Request:
    def __init__(self, rows, model, mode, context):
        self.rows, self.model, self.mode, self.context = rows, model, mode, context
        self.out, self.left, self.error = [None] * len(rows), len(rows), None
        self.ready = threading.Event()


class Engine:
    """Generates for several threads at once.

    Waiting rows are grouped by adapter (mode) and by token limit: a batch runs until its
    longest reply ends, so spoken turns do not wait for a settlement. The largest group
    goes first, unless some row has been passed over four times."""

    QUIET = 0.05                    # seconds without a new request before a part batch goes
    workers = AUTO_WORKERS

    def __init__(self, torch, pad_id, lock, log=print):
        self.torch, self.pad_id, self.lock, self.log = torch, pad_id, lock, log
        self.max_rows = max(1, int(os.environ.get("GEN_BATCH", "32")))
        self.cond = threading.Condition()
        self.queue = []                                     # [request, row number, passes]
        self.last = 0.0
        self.thread = None
        self.batches = self.sequences = 0

    def submit(self, rows, model, mode="base", context=None):
        """Blocks until the rows are generated. context: a function returning the context
        in which this mode generates (adapters switched off, another adapter chosen)."""
        if _abort.is_set():
            raise RuntimeError("stopped: another meeting failed")
        req = _Request(rows, model, mode, context or contextlib.nullcontext)
        if not rows:
            return []
        with self.cond:
            if self.thread is None:
                self.thread = threading.Thread(target=self._loop, daemon=True)
                self.thread.start()
            self.queue += [[req, i, 0] for i in range(len(rows))]
            self.last = time.monotonic()
            self.cond.notify_all()
        req.ready.wait()
        if req.error is not None:
            raise req.error
        return req.out

    def _take(self):
        """The next batch. Waits while more requests are likely to arrive."""
        with self.cond:
            while True:
                if not self.queue:
                    self.cond.wait()
                    continue
                callers = len({id(q[0]) for q in self.queue})
                quiet = time.monotonic() - self.last
                if callers >= max(1, _playing) or quiet >= self.QUIET:
                    break
                self.cond.wait(self.QUIET - quiet)
            groups = collections.OrderedDict()
            for q in self.queue:
                row = q[0].rows[q[1]]
                key = (id(q[0].model), q[0].mode, row.max_tokens, row.stop_ids)
                groups.setdefault(key, []).append(q)
            late = [g for g in groups.values() if g[0][2] >= 4]
            batch = (late[0] if late else max(groups.values(), key=len))[:self.max_rows]
            taken = {id(q) for q in batch}
            self.queue = [q for q in self.queue if id(q) not in taken]
            for q in self.queue:
                q[2] += 1
            return batch

    def _run(self, rows, req):
        torch = self.torch
        try:
            with self.lock, torch.no_grad(), req.context():
                req.model.eval()
                work = generate if rows[0].max_tokens else last_states
                out = work(torch, req.model, rows, self.pad_id)
            self.batches += 1
            self.sequences += len(rows)
            if rows[0].max_tokens and "transformers" not in GENERATED_BY:
                GENERATED_BY.append("transformers")
            return out
        except torch.cuda.OutOfMemoryError:
            if len(rows) == 1:
                raise
        # outside the except block: the failed attempt's tensors are released by now
        torch.cuda.empty_cache()
        half = len(rows) // 2
        self.max_rows = max(1, min(self.max_rows, half))
        self.log("out of GPU memory with %d sequences: going on with at most %d"
                 % (len(rows), self.max_rows))
        return self._run(rows[:half], req) + self._run(rows[half:], req)

    def _loop(self):
        while True:
            batch = self._take()
            try:
                out, error = self._run([q[0].rows[q[1]] for q in batch], batch[0][0]), None
            except BaseException as e:                      # handed to the waiting threads
                out, error = [None] * len(batch), e
            for (req, i, _), ids in zip(batch, out):
                req.out[i], req.left = ids, req.left - 1
                if error is not None:
                    req.error = error
                if req.left == 0:
                    req.ready.set()


# ------------------------------------------------------------------ vLLM
LORA_RANKS = (8, 16, 32, 64, 128, 256, 320, 512)            # what vLLM accepts


def one_model(*specs):
    """Do these names stand for at most one model on this GPU? Two do not fit beside each
    other in vLLM, which takes all the memory it is given."""
    return len({s for s in specs if s and s != "mock" and not s.startswith("api:")}) <= 1


def _gpu_memory():
    """-> (free, total) GB of the first visible GPU, or None without one."""
    import torch
    if not torch.cuda.is_available():
        return None
    torch.cuda.empty_cache()
    return tuple(x / 2 ** 30 for x in torch.cuda.mem_get_info(0))


def start_vllm(spec, dtype="bfloat16", lora_rank=0, reserve=3.0, beside=False):
    """A VLLMEngine for a model on disk, or None: transformers has to generate.

    lora_rank  the rank of the adapters that will be asked for, 0 for none
    reserve    GB left free for what else this step puts on the GPU
    beside     the model's weights are on the GPU already and stay there (DAT). vLLM then
               takes a bounded amount, and only if enough of it is left for its cache."""
    choice = os.environ.get("LLM_ENGINE", "").strip().lower()
    if choice not in ("", "auto", "vllm", "transformers"):
        raise SystemExit("LLM_ENGINE=%s: give vllm or transformers" % choice)

    def no(why):
        if choice == "vllm":
            raise SystemExit("LLM_ENGINE=vllm, but " + why)
        LOG("transformers generates: " + why)

    path = find(spec)
    if choice == "transformers":
        return no("LLM_ENGINE=transformers")
    if not os.path.isdir(path):
        return None                                 # load() says what is missing
    if importlib.util.find_spec("vllm") is None:
        return no("vLLM is not installed (pip install -r requirements-vllm.txt)")
    if _gpu_memory() is None:
        return no("vLLM needs a GPU")
    reserve = float(os.environ.get("VLLM_RESERVE_GB") or reserve)
    weights = sum(os.path.getsize(os.path.join(path, f)) for f in os.listdir(path)
                  if f.endswith(".safetensors")) / 2 ** 30
    need = weights + 2 + (8 if beside else 3)       # 2: buffers; the rest: vLLM's cache
    for wait in range(13):                          # the step before may still be leaving
        free, total = _gpu_memory()
        if free - reserve >= need or total - reserve < need or beside:
            break
        time.sleep(5)
    room = free - reserve
    if room < need:
        return no("vLLM wants %.0f GB of GPU memory for %s and %.0f of %.0f GB are left"
                  % (need, spec, max(0, room), total))
    if beside:
        room = min(room, weights + 2 + 20)
    return VLLMEngine(path, spec, dtype, lora_rank, min(0.92, room / total), beside)


class VLLMEngine:
    """vLLM behind Engine's interface: submit(rows, adapter) blocks until the rows are
    generated. `adapter` is the folder of a LoRA adapter, or None for the plain model. One
    thread owns vLLM; it hands over new rows between two tokens of the running ones."""

    def __init__(self, path, name, dtype, lora_rank, share, beside=False):
        # read by vLLM when it is imported
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
        os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")
        import vllm
        from vllm.lora.request import LoRARequest
        self.vllm, self.LoRARequest = vllm, LoRARequest
        with open(os.path.join(path, "config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        text = cfg.get("text_config") or cfg
        self.max_len = int(os.environ.get("VLLM_MAX_LEN") or 16384)
        self.max_len = min(self.max_len, text.get("max_position_embeddings") or self.max_len)
        more = {}
        if lora_rank:
            more.update(enable_lora=True, max_loras=1, max_lora_rank=min(
                r for r in LORA_RANKS if r >= lora_rank))
        if beside:
            more.update(enable_prompt_embeds=True)
        if "vision_config" in cfg:                  # Qwen3.5: only its text half is used
            more.update(language_model_only=True)
        self.workers = 64 if beside else 128        # meetings played at once by default
        self.label = "vLLM %s" % getattr(vllm, "__version__", "?")
        LOG("%s generates with %s (%.0f%% of the GPU); starting it takes a minute or two"
            % (self.label, name, 100 * share))
        self.llm = vllm.LLM(model=path, dtype=dtype, seed=0, max_model_len=self.max_len,
                            gpu_memory_utilization=round(share, 3), **more)
        self.engine = self.llm.llm_engine
        self.embed = None               # DAT: (ids, prefix) -> the prompt's embeddings
        self.adapters = {}              # folder -> LoRARequest
        self.cond = threading.Condition()
        self.new, self.open, self.count = [], {}, 0
        self.dead, self.closing = None, False
        if self.label not in GENERATED_BY:
            GENERATED_BY.append(self.label)
        atexit.register(self.close)
        # `kill` must end the process that holds the GPU too, so leave by way of atexit
        if threading.current_thread() is threading.main_thread() \
                and signal.getsignal(signal.SIGTERM) == signal.SIG_DFL:
            signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        threading.Thread(target=self._loop, daemon=True).start()

    def submit(self, rows, adapter=None, mode="base", context=None):
        """mode and context are Engine's and not needed here."""
        if _abort.is_set():
            raise RuntimeError("stopped: another meeting failed")
        if not rows:
            return []
        for r in rows:
            if len(r) + r.max_tokens > self.max_len:
                raise RuntimeError("a prompt of %d tokens and a reply of up to %d do not fit "
                                   "into VLLM_MAX_LEN=%d" % (len(r), r.max_tokens,
                                                             self.max_len))
        jobs = [(self._prompt(r), self._params(r)) for r in rows]
        req = _Request(rows, adapter, mode, None)
        with self.cond:
            if self.dead is not None:
                raise RuntimeError("vLLM stopped: %r" % self.dead)
            self.new += [(req, i, job) for i, job in enumerate(jobs)]
            self.cond.notify_all()
        req.ready.wait()
        if req.error is not None:
            raise req.error
        return req.out

    def _prompt(self, row):
        if row.prefix is None:
            return {"prompt_token_ids": row.ids}
        return {"prompt_embeds": self.embed(row.ids, row.prefix)}

    def _params(self, row):
        hot = row.temperature > 0
        return self.vllm.SamplingParams(
            max_tokens=row.max_tokens, temperature=row.temperature if hot else 0.0,
            top_p=row.top_p if hot else 1.0, top_k=row.top_k if hot and row.top_k > 0 else -1,
            seed=row.seed if hot else None, stop_token_ids=list(row.stop_ids),
            detokenize=False)

    def _lora(self, folder):
        if folder is None:
            return None
        folder = os.path.abspath(folder)
        if folder not in self.adapters:
            n = len(self.adapters) + 1
            self.adapters[folder] = self.LoRARequest("adapter%d" % n, n, folder)
        return self.adapters[folder]

    @staticmethod
    def _deliver(req, i, ids, error=None):
        req.out[i], req.left = ids, req.left - 1
        if error is not None:
            req.error = error
        if req.left == 0:
            req.ready.set()

    def _loop(self):
        while True:
            with self.cond:
                while not self.new and not self.open:
                    self.cond.wait()
                new, self.new = self.new, []
            try:
                for req, i, (prompt, params) in new:
                    self.count += 1
                    try:
                        self.engine.add_request(str(self.count), prompt, params,
                                                lora_request=self._lora(req.model))
                    except (ValueError, TypeError) as e:        # this row only
                        self._deliver(req, i, None, e)
                    else:
                        self.open[str(self.count)] = (req, i)
                for o in self.engine.step() if self.open else ():
                    if not o.finished:
                        continue
                    req, i = self.open.pop(o.request_id)
                    row = req.rows[i]
                    ids = list(o.outputs[0].token_ids)[:row.max_tokens]
                    end = next((k for k, t in enumerate(ids) if t in row.stop_ids), None)
                    self._deliver(req, i, ids if end is None else ids[:end + 1])
            except BaseException as e:                          # vLLM itself is gone
                with self.cond:
                    self.dead = e
                    lost, self.new = new + self.new, []
                if not self.closing:
                    LOG("vLLM stopped: %r" % e)
                error = RuntimeError("vLLM stopped: %r" % e)
                for req in {id(r): r for r in [x[0] for x in lost]
                            + [x[0] for x in self.open.values()]}.values():
                    req.error = error
                    req.ready.set()
                return

    def close(self):
        """End vLLM's own process, which holds the GPU memory."""
        self.closing = True
        core = getattr(self.engine, "engine_core", None)
        if core is not None and hasattr(core, "shutdown"):
            try:
                core.shutdown()
            except Exception:
                pass


def rows_for(prompt_ids, n, max_tokens, temperature, top_p, top_k, stop_ids, **prefix):
    """n rows for one prompt (one if greedy: greedy has one answer)."""
    n = n if temperature and temperature > 0 else 1
    return [Row(prompt_ids, max_tokens, temperature, top_p, top_k, stop_ids, next_seed(),
                **prefix) for _ in range(n)]


def stop_ids(tok, model, *more):
    """Every token that ends a reply: the tokenizer's, the model's own list, and `more`.
    model: the model, or its folder when its weights are not loaded here."""
    if isinstance(model, str):
        own = None
        for name in ("generation_config.json", "config.json"):
            if own is None and os.path.exists(os.path.join(model, name)):
                with open(os.path.join(model, name), encoding="utf-8") as f:
                    own = json.load(f).get("eos_token_id")
    else:
        own = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    own = own if isinstance(own, (list, tuple)) else [own]
    return {i for i in [tok.eos_token_id, *own, *more] if i is not None}
