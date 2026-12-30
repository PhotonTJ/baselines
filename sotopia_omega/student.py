"""The student: the model SOTOPIA-Omega trains, by supervised fine-tuning on the corpus.

Four kinds, one interface (`chat(...)` like any model in llm.py, so a meeting can be
played by it; plus the training methods):

    Student       a causal LM with LoRA adapters. Needs PyTorch and peft.
    ServedStudent a trained checkpoint that only speaks, through vLLM (steps 3 and 4). No
                  weights in this process, so nothing to train.
    StubStudent   a scripted stand-in with the same methods, for the smoke test on a
                  machine without PyTorch. Learns nothing; its losses are made-up numbers.
    (untrained)   not a class: the base model itself, from llm.make_llm.

THE LOSS. For a batch B of examples (prompt, target):

    loss = - sum over B of sum over the target's tokens of log p(token | prompt, earlier
             target tokens)  /  number of target tokens in B

the ordinary supervised fine-tuning loss, target tokens only (the end-of-turn token
included, so the student learns to stop); the prompt is conditioned on, never scored.
Each example is its own forward and backward pass, so only one sequence is in memory at a
time; the gradients are accumulated and one optimiser step is taken per batch. That is the
same update as a padded batch of 32.

EXACTLY WHAT IS SEEN AT TEST TIME. The prompt tokens are produced by the tokenizer's chat
template with thinking switched off - the same call the model is generated from.

MEMORY. The adapters are attached to one copy of the base model. `base_view()` is that
copy with the adapters switched off: the untrained participants of a meeting in which only
the chair is the student, and the "before training" meetings.
"""
import json
import math
import os
import re
import threading

import llm as llm_mod
import localmodel

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
META = "student.json"


# ------------------------------------------------------------------ text <-> tokens
class HFCodec:
    """Prompt and target token ids through a Hugging Face tokenizer's chat template."""

    def __init__(self, hf):
        self.hf, self.tok = hf, hf.tok
        self.end_id = self._end_of_turn()

    def _end_of_turn(self):
        """The token the template puts after an assistant turn (<|im_end|>, <|eot_id|>,
        ...). It is part of every training target, so the student learns to stop."""
        probe = "@@PROBE@@"
        try:
            text = self.tok.apply_chat_template(
                [{"role": "user", "content": "u"}, {"role": "assistant", "content": probe}],
                tokenize=False, add_generation_prompt=False)
        except Exception:
            text = ""
        tail = text.split(probe, 1)[1] if probe in text else ""
        m = re.match(r"\s*(<[^<>\s]+>)", tail)
        if m:
            tid = self.tok.convert_tokens_to_ids(m.group(1))
            if isinstance(tid, int) and tid >= 0 and tid != self.tok.unk_token_id:
                return tid
        return self.tok.eos_token_id

    def prompt_ids(self, messages):
        return list(self.tok(self.hf.render(messages), add_special_tokens=False)["input_ids"])

    def target_ids(self, text):
        return list(self.tok(text, add_special_tokens=False)["input_ids"]) + [self.end_id]


class ByteCodec:
    """For --llm tiny: bytes as tokens, a trivial chat format. Smoke tests only."""
    pad_id, bos_id, end_id, vocab = 256, 257, 258, 259
    keep = 1500                     # bytes of prompt kept, so a CPU run stays fast

    def prompt_ids(self, messages):
        text = "".join("<%s>\n%s\n" % (m["role"], m["content"]) for m in messages)
        return [self.bos_id] + list((text + "<assistant>\n").encode("utf-8"))[-self.keep:]

    def target_ids(self, text):
        return list(text.encode("utf-8")) + [self.end_id]

    def decode(self, ids):
        return bytes(i for i in ids if i < 256).decode("utf-8", "replace")


def _tiny_model(torch):
    """A 2-layer random Llama-shaped model (same module names as the real ones, so the
    LoRA code path is the real one). Built from a fixed seed so a saved adapter fits the
    model that is rebuilt when it is loaded."""
    from transformers import LlamaConfig, LlamaForCausalLM
    state = torch.random.get_rng_state()
    torch.manual_seed(1234)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=ByteCodec.vocab, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
        max_position_embeddings=8192, pad_token_id=ByteCodec.pad_id,
        bos_token_id=ByteCodec.bos_id, eos_token_id=ByteCodec.end_id))
    torch.random.set_rng_state(state)
    return model


class _TinyBase:
    """The tiny model with its adapters off."""
    local = True

    def __init__(self, student):
        self.student, self.name = student, "tiny (adapters off)"

    def chat(self, messages, **kw):
        return self.student.chat(messages, use_adapter=False, **kw)


# ------------------------------------------------------------------ the student
class Student:
    kind, local = "student", True

    def __init__(self, base, args, hf=None, checkpoint=None):
        """base: a Hugging Face id / folder, or "tiny". checkpoint: a folder written by
        save(), or None for fresh adapters. hf: an llm.HFChat of the same base that is
        already loaded (its weights are used instead of loading a second copy)."""
        import torch
        try:
            from peft import LoraConfig, PeftModel, get_peft_model
        except ImportError:
            raise SystemExit("training and loading a student need the peft package: "
                             "pip install peft")
        self.torch = torch
        self.base = base
        self.cutoff = getattr(args, "cutoff_len", 4096)
        self.lora = {"r": args.lora_r, "alpha": args.lora_alpha,
                     "dropout": args.lora_dropout}
        if checkpoint:
            self.lora = read_meta(checkpoint).get("lora", self.lora)
        if base == "tiny":
            self.hf, self.codec = None, ByteCodec()
            model = _tiny_model(torch)
            self.engine = localmodel.Engine(torch, self.codec.pad_id, threading.Lock())
        else:
            self.hf = hf if (hf is not None and getattr(hf, "name", None) == base
                             and getattr(hf, "adapter", 1) is None) \
                else llm_mod.HFChat(base, args.llm_dtype, args.llm_device_map, weights=True)
            self.codec = HFCodec(self.hf)
            model = self.hf.model
        if checkpoint:
            model = PeftModel.from_pretrained(model, checkpoint, is_trainable=True)
        else:
            model = get_peft_model(model, LoraConfig(
                r=self.lora["r"], lora_alpha=self.lora["alpha"],
                lora_dropout=self.lora["dropout"], bias="none", task_type="CAUSAL_LM",
                target_modules=list(LORA_TARGETS)))
        for p in model.parameters():
            if p.requires_grad:                 # adapters in float32 whatever the base is
                p.data = p.data.float()
        model.eval()
        self.model = model
        if self.hf is not None:
            self.hf.adapter = model             # llm.HFChat now generates through it
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.opt = self.sched = None
        self.name = "%s student (%s, LoRA r%d)" % (
            "trained" if checkpoint else "fresh", base, self.lora["r"])

    @property
    def device(self):
        return next(self.model.parameters()).device

    def n_trainable(self):
        return sum(p.numel() for p in self.params)

    # ---- speaking ----
    def chat(self, messages, max_tokens=128, temperature=0.8, top_p=0.95, top_k=20, n=1,
             use_adapter=True):
        if self.hf is not None:
            return self.hf.chat(messages, max_tokens=max_tokens, temperature=temperature,
                                top_p=top_p, top_k=top_k, n=n, use_adapter=use_adapter)
        ids = self.codec.prompt_ids(messages)[-(8192 - max_tokens - 8):]   # tiny's window
        rows = localmodel.rows_for(ids, n, max_tokens, temperature, top_p, top_k,
                                   [self.codec.end_id])
        out = self.engine.submit(rows, self.model, "adapter") if use_adapter else \
            self.engine.submit(rows, self.model, "base", self.model.disable_adapter)
        replies = [self.codec.decode(o) for o in out]
        return replies * n if len(replies) == 1 and n > 1 else replies

    def base_view(self):
        """The same weights with the adapters off (the untrained model)."""
        return llm_mod.BaseView(self.hf) if self.hf is not None else _TinyBase(self)

    def switch(self, checkpoint):
        """Replace the adapters in memory by those of another checkpoint of the same
        base and shape (step 3 plays every epoch's checkpoint on one loaded model)."""
        self._switched = getattr(self, "_switched", 0) + 1
        name = "checkpoint%d" % self._switched
        old = self.model.active_adapter
        old = old[0] if isinstance(old, (list, tuple)) else old
        self.model.load_adapter(checkpoint, adapter_name=name)
        self.model.set_adapter(name)
        try:
            self.model.delete_adapter(old)
        except Exception:                       # an old peft without delete_adapter
            pass
        for n, p in self.model.named_parameters():
            if "lora_" in n:
                p.data = p.data.float()
        self.model.eval()
        self.name = "trained student (%s, %s)" % (self.base, os.path.basename(checkpoint))

    # ---- scoring one example ----
    def _fit(self, messages, target):
        prompt = self.codec.prompt_ids(messages)
        tgt = self.codec.target_ids(target)
        room = max(1, self.cutoff - len(tgt))
        cut = len(prompt) > room
        if cut:                                 # keep the most recent part of the meeting
            prompt = prompt[-room:]
        return prompt, tgt, cut

    def lengths(self, items):
        """(tokens of prompt + target, whether the prompt lost its start) per example."""
        out = []
        for e in items:
            prompt = self.codec.prompt_ids(e["messages"])
            tgt = self.codec.target_ids(e["target"])
            out.append((len(prompt) + len(tgt), len(prompt) > max(1, self.cutoff - len(tgt))))
        return out

    def _nll(self, messages, target):
        """-> (summed negative log-likelihood of the target's tokens, as a tensor;
        number of target tokens)."""
        torch = self.torch
        prompt, tgt, _ = self._fit(messages, target)
        x = torch.tensor([prompt + tgt], device=self.device)
        logits = self.model(input_ids=x).logits
        # position i predicts token i+1: the target starts at len(prompt)
        logits = logits[0, len(prompt) - 1:-1].float()
        nll = torch.nn.functional.cross_entropy(
            logits, x[0, len(prompt):].to(logits.device), reduction="sum")
        return nll, len(tgt)

    # ---- learning ----
    def start_training(self, lr, total_steps, warmup_steps, weight_decay, max_grad_norm,
                       cutoff_len, scheduler="cosine", grad_checkpointing=False):
        torch = self.torch
        self.cutoff = cutoff_len
        self.max_grad_norm = max_grad_norm
        self.opt = torch.optim.AdamW(self.params, lr=lr, weight_decay=weight_decay)

        def factor(step):
            if step < warmup_steps:
                return (step + 1) / max(1, warmup_steps)
            if scheduler == "constant":
                return 1.0
            done = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, done))))

        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, factor)
        if grad_checkpointing and self.base != "tiny":
            self.model.gradient_checkpointing_enable()
            self.model.enable_input_require_grads()     # else no gradient reaches LoRA

    def sft_step(self, batch):
        """One optimiser step on a batch of examples."""
        torch = self.torch
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        total = sum(len(self.codec.target_ids(e["target"])) for e in batch)
        nll_sum = 0.0
        for e in batch:
            nll, _ = self._nll(e["messages"], e["target"])
            (nll / total).backward()
            nll_sum += float(nll.detach())
        lr = self.sched.get_last_lr()[0]
        grad_norm = float(torch.nn.utils.clip_grad_norm_(self.params, self.max_grad_norm))
        self.opt.step()
        self.sched.step()
        self.model.eval()
        return {"loss": nll_sum / max(1, total), "tokens": total, "examples": len(batch),
                "grad_norm": grad_norm, "lr": lr}

    def eval_loss(self, items):
        """Mean negative log-likelihood per target token over `items`, no gradient."""
        torch = self.torch
        self.model.eval()
        nll_sum, tokens = 0.0, 0
        with torch.no_grad():
            for e in items:
                nll, n = self._nll(e["messages"], e["target"])
                nll_sum += float(nll)
                tokens += n
        return nll_sum / max(1, tokens)

    def save(self, path, extra=None):
        os.makedirs(path, exist_ok=True)
        self.model.save_pretrained(path)        # the adapters only
        meta = {"base": self.base, "tuning": "lora", "lora": self.lora}
        meta.update(extra or {})
        with open(os.path.join(path, META), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1)


# ------------------------------------------------------------------ through vLLM
class ServedStudent:
    """A checkpoint of Student.save() behind vLLM: chat, base_view and switch."""
    kind, local = "student", True

    def __init__(self, hf, checkpoint):
        """hf: an llm.HFChat whose engine is vLLM, started for adapters of this rank."""
        self.hf, self.engine, self.base = hf, hf.engine, hf.name
        self.switch(checkpoint)

    def n_trainable(self):
        return 0

    def chat(self, messages, **kw):
        return self.hf.chat(messages, **kw)

    def base_view(self):
        return llm_mod.BaseView(self.hf)

    def switch(self, checkpoint):
        self.hf.adapter = checkpoint
        self.name = "trained student (%s, %s)" % (self.base, os.path.basename(checkpoint))


# ------------------------------------------------------------------ scripted stand-in
class StubStudent:
    """--llm mock. Same methods as Student, no PyTorch, learns nothing."""
    kind, local, base = "stub", False, "mock"

    def __init__(self, args, checkpoint=None):
        from mock_llm import MockChat
        self.backend = MockChat(seed=None)
        self.steps = 0
        self.name = "scripted stand-in%s" % (" (from %s)" % checkpoint if checkpoint else "")

    def n_trainable(self):
        return 0

    def chat(self, messages, **kw):
        kw.pop("use_adapter", None)
        return self.backend.chat(messages, **kw)

    def base_view(self):
        return self.backend

    def switch(self, checkpoint):
        read_meta(checkpoint)
        self.name = "scripted stand-in (from %s)" % checkpoint

    def lengths(self, items):
        return [(len(" ".join(m["content"] for m in e["messages"]).split())
                 + len(e["target"].split()), False) for e in items]

    def start_training(self, lr, total_steps, warmup_steps, *a, **k):
        self.lr, self.total, self.warm, self.steps = lr, total_steps, warmup_steps, 0

    def sft_step(self, batch):
        self.steps += 1
        lr = self.lr * min(1.0, self.steps / max(1, self.warm))
        return {"loss": 0.4 + 2.0 / (1.0 + 0.3 * self.steps), "tokens": 40 * len(batch),
                "examples": len(batch), "grad_norm": 1.0, "lr": lr}

    def eval_loss(self, items):
        return 0.5 + 2.0 / (1.0 + 0.3 * self.steps) + 0.002 * self.steps

    def save(self, path, extra=None):
        os.makedirs(path, exist_ok=True)
        meta = {"base": "mock", "tuning": "none"}
        meta.update(extra or {})
        with open(os.path.join(path, META), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1)


# ------------------------------------------------------------------ construction
def read_meta(checkpoint):
    path = os.path.join(checkpoint, META)
    if not os.path.exists(path):
        raise SystemExit("%s is not a student checkpoint (no %s)" % (checkpoint, META))
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def fresh(args):
    """A student ready to be trained on --llm."""
    if args.llm == "mock":
        return StubStudent(args)
    if args.llm.startswith("api:"):
        raise SystemExit("a served model cannot be trained here: give --llm a Hugging "
                         "Face id or a local folder")
    return Student(args.llm, args)


def load(checkpoint, args, hf=None):
    """A trained student from a folder written by save(). The base model is read from
    the checkpoint."""
    meta = read_meta(checkpoint)
    if meta["base"] == "mock":
        return StubStudent(args, checkpoint)
    if meta["base"] != "tiny" and hf is None:
        hf = llm_mod.HFChat(meta["base"], args.llm_dtype, args.llm_device_map,
                            lora_rank=meta["lora"]["r"])
        if hf.model is None:
            return ServedStudent(hf, checkpoint)
    return Student(meta["base"], args, hf=hf, checkpoint=checkpoint)
