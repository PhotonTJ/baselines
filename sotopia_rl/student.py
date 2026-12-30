"""The models step 2 trains: the policy and the reward model, as LoRA adapters on ONE copy
of the base model.

    adapter "policy"  the policy: BC trains it, GRPO goes on training it
    adapter "ref"     a frozen copy of the BC adapter: GRPO's KL reference
    adapter "rm"      the reward model's adapter, plus a linear head (hidden size -> 1)
                      on the last position's final hidden state: a scalar for
                      (prompt, action)
    adapters off      the untrained model (the participants the policy does not play,
                      and the "untrained" row)

One copy of the 8B weights in memory serves all four; only the small adapters differ.
The paper trains the reward model as a separate Qwen2.5-7B with LoRA and a scalar output,
which is the same function.

THE LOSSES
    BC      the ordinary supervised loss on the action's tokens (the end-of-turn token
            included), the prompt conditioned on, never scored; summed over the batch's
            target tokens and divided by their number.
    RM      mean squared error between the scalar and the combined label (paper Eq. 5).
    GRPO    for one state, G candidates are sampled from the policy and scored; the
            advantage of candidate i is (r_i - mean) / (std + 1e-4) over its group (std
            with n - 1, as TRL). Per token of a candidate:
                loss = - exp(logp - logp.detach()) * advantage + beta * KL
                KL   = exp(ref - logp) - (ref - logp) - 1     (the k3 estimate, as TRL)
            averaged over the candidate's tokens, then over the step's candidates (TRL's
            original "grpo" loss with one update per generation batch, so the ratio is 1
            and only its gradient matters). A group whose candidates all scored the same
            has no advantage and is skipped (counted).

Each sequence is its own forward and backward pass; gradients are accumulated and one
optimiser step is taken per batch. Long prompts lose their START (the most recent part of
the meeting is kept) to fit --cutoff_len.

`StubStudent` (--llm mock) has the same methods with no PyTorch: it lets every step run
on a laptop. Its losses and scores are made-up numbers.
"""
import json
import math
import os
import re
import shutil
import threading

import llm as llm_mod
import localmodel

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
META = "student.json"
HEAD = "rm_head.pt"


# ------------------------------------------------------------------ text <-> tokens
class HFCodec:
    def __init__(self, hf):
        self.hf, self.tok = hf, hf.tok
        self.end_id = self._end_of_turn()
        self.stop_ids = {self.end_id, self.tok.eos_token_id}

    def _end_of_turn(self):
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

    def decode(self, ids):
        return llm_mod._strip_thinking(self.tok.decode(ids, skip_special_tokens=True))


class ByteCodec:
    """For --llm tiny: bytes as tokens, a trivial chat format. Smoke tests only."""
    pad_id, bos_id, end_id, vocab = 256, 257, 258, 259
    stop_ids = {258}
    keep = 1500                     # bytes of prompt kept, so a CPU run stays fast

    def prompt_ids(self, messages):
        text = "".join("<%s>\n%s\n" % (m["role"], m["content"]) for m in messages)
        return [self.bos_id] + list((text + "<assistant>\n").encode("utf-8"))[-self.keep:]

    def target_ids(self, text):
        return list(text.encode("utf-8")) + [self.end_id]

    def decode(self, ids):
        return bytes(i for i in ids if i < 256).decode("utf-8", "replace")


def _tiny_model(torch):
    """A 2-layer random Llama-shaped model (the real module names, so the LoRA code path
    is the real one), built from a fixed seed so a saved adapter fits a rebuilt model."""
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


class _View:
    """A model-like object that speaks through one adapter (or none)."""
    local = True

    def __init__(self, student, adapter, name):
        self.student, self.adapter, self.name = student, adapter, name

    def chat(self, messages, **kw):
        return self.student.chat(messages, adapter=self.adapter, **kw)


# ------------------------------------------------------------------ the real thing
class Student:
    kind, local = "student", True

    def __init__(self, base, args, hf=None):
        import torch
        try:
            import peft  # noqa: F401
        except ImportError:
            raise SystemExit("training and loading adapters need the peft package: "
                             "pip install peft")
        self.torch = torch
        self.base = base
        self.cutoff = getattr(args, "cutoff_len", 4096)
        self.args = args
        if base == "tiny":
            self.hf, self.codec = None, ByteCodec()
            self.base_model = _tiny_model(torch)
            self.engine = localmodel.Engine(torch, self.codec.pad_id, threading.Lock())
        else:
            self.hf = hf if hf is not None and getattr(hf, "name", None) == base \
                else llm_mod.HFChat(base, args.llm_dtype, args.llm_device_map, weights=True)
            self.codec = HFCodec(self.hf)
            self.base_model = self.hf.model
            self.engine = self.hf.engine
        self.hidden = self.base_model.config.hidden_size
        self.model = None                   # the PeftModel, once there is an adapter
        self.heads, self.lora, self.meta = {}, {}, {}
        self.active = None
        self.opt = self.sched = None
        self.name = "%s (adapters: none)" % base

    # ---- adapters ----
    @property
    def device(self):
        return next(self.base_model.parameters()).device

    def _config(self, lora):
        from peft import LoraConfig
        return LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                          bias="none", task_type="CAUSAL_LM", target_modules=list(LORA_TARGETS))

    def _after_change(self):
        for n, p in self.model.named_parameters():
            if "lora_" in n:
                p.data = p.data.float()     # adapters in float32 whatever the base is
        self.model.eval()
        if self.hf is not None:
            self.hf.adapter = self.model    # llm.HFChat generates through it

    def new(self, name, lora, head=False):
        """Fresh adapter `name`; head=True adds the reward model's scalar head."""
        from peft import get_peft_model
        if self.model is None:
            self.model = get_peft_model(self.base_model, self._config(lora), adapter_name=name)
        else:
            self.model.add_adapter(name, self._config(lora))
        self.lora[name] = dict(lora)
        if head:
            self.heads[name] = self._head()
        self._after_change()
        self.use(name)

    def _head(self):
        torch = self.torch
        head = torch.nn.Linear(self.hidden, 1).to(self.device).float()
        torch.nn.init.normal_(head.weight, std=1.0 / math.sqrt(self.hidden))
        torch.nn.init.zeros_(head.bias)
        return head

    def load(self, name, path, trainable=True):
        """Adapter `name` from a folder written by save(). A name already loaded is
        overwritten in place (restore)."""
        from peft import PeftModel
        if name in self.lora:
            return self.restore(name, path)
        meta = read_meta(path)
        if self.model is None:
            self.model = PeftModel.from_pretrained(self.base_model, path, adapter_name=name,
                                                   is_trainable=trainable)
        else:
            self.model.load_adapter(path, adapter_name=name, is_trainable=trainable)
        self.lora[name] = meta.get("lora", {})
        self.meta[name] = meta
        if os.path.exists(os.path.join(path, HEAD)):
            head = self._head()
            head.load_state_dict(self.torch.load(os.path.join(path, HEAD),
                                                 map_location=self.device))
            self.heads[name] = head
        self._after_change()
        self.use(name)

    def restore(self, name, path):
        """Put the weights saved in `path` back into the loaded adapter `name` (and its
        head): the best checkpoint after training went on past it."""
        from peft.utils import load_peft_weights, set_peft_model_state_dict
        set_peft_model_state_dict(self.model, load_peft_weights(path, device=str(self.device)),
                                  adapter_name=name)
        if name in self.heads and os.path.exists(os.path.join(path, HEAD)):
            self.heads[name].load_state_dict(self.torch.load(os.path.join(path, HEAD),
                                                             map_location=self.device))
        self.meta[name] = read_meta(path)
        self._after_change()
        self.use(name)

    def drop(self, name):
        if self.model is None or name not in self.lora:
            return
        others = [n for n in self.lora if n != name]
        if self.active == name and others:
            self.use(others[0])
        try:
            self.model.delete_adapter(name)
        except Exception:                   # an old peft: leave it loaded, unused
            pass
        self.lora.pop(name, None)
        self.heads.pop(name, None)

    def use(self, name):
        self.model.set_adapter(name)
        self.active = name
        self.name = "%s (adapter %s)" % (self.base, name)

    def params(self, name):
        ps = [p for n, p in self.model.named_parameters()
              if ("lora_A.%s." % name in n or "lora_B.%s." % name in n)]
        if name in self.heads:
            ps += list(self.heads[name].parameters())
        return ps

    def n_trainable(self, name="policy"):
        return sum(p.numel() for p in self.params(name)) if name in self.lora else 0

    # ---- speaking ----
    def chat(self, messages, max_tokens=128, temperature=0.8, top_p=0.95, top_k=20, n=1,
             adapter="policy"):
        """adapter None: the base model."""
        out = self.sample(messages, n, max_tokens, temperature, top_p, top_k, adapter)
        return [text for text, _ in out]

    def view(self, adapter="policy", name=None):
        return _View(self, adapter, name or "%s + %s" % (self.base, adapter or "no adapter"))

    def base_view(self):
        return self.view(None, "%s (untrained)" % self.base)

    def _context(self, adapter):
        import contextlib
        if self.model is None:
            return contextlib.nullcontext()
        if adapter is None:
            return self.model.disable_adapter()
        if adapter != self.active:
            self.use(adapter)
        return contextlib.nullcontext()

    def sample(self, messages, n, max_tokens, temperature, top_p=1.0, top_k=0,
               adapter="policy"):
        """-> [(text, completion token ids incl. the stop token)] * n."""
        return self.sample_many([(messages, max_tokens)], n, temperature, top_p, top_k,
                                adapter)[0]

    def sample_many(self, prompts, n, temperature, top_p=1.0, top_k=0, adapter="policy"):
        """prompts: [(messages, max_tokens)], generated together. -> one sample() result
        per prompt."""
        rows = []
        for messages, max_tokens in prompts:
            ids = self.codec.prompt_ids(messages)
            if self.hf is None:
                ids = ids[-(8192 - max_tokens - 8):]       # the tiny model's window
            rows.append(localmodel.rows_for(ids, n, max_tokens, temperature, top_p, top_k,
                                            [i for i in self.codec.stop_ids if i is not None]))
        out = iter(self.engine.submit(
            [r for group in rows for r in group],
            self.model if self.model is not None else self.base_model,
            "adapter %s" % adapter, lambda: self._context(adapter)))
        result = []
        for group in rows:
            got = [(self.codec.decode(c), c) for c in (next(out) for _ in group)]
            result.append(got * n if len(got) == 1 and n > 1 else got)
        return result

    # ---- scoring ----
    def _fit(self, prompt, tgt):
        room = max(1, self.cutoff - len(tgt))
        cut = len(prompt) > room
        return (prompt[-room:] if cut else prompt), cut

    def lengths(self, items):
        out = []
        for e in items:
            prompt = self.codec.prompt_ids(e["messages"])
            tgt = self.codec.target_ids(e["target"])
            out.append((len(prompt) + len(tgt), len(prompt) > max(1, self.cutoff - len(tgt))))
        return out

    def _token_logprobs(self, prompt, comp):
        """log p of each completion token (a tensor, with grad if enabled)."""
        torch = self.torch
        prompt, _ = self._fit(prompt, comp)
        x = torch.tensor([prompt + comp], device=self.device)
        logits = self.model(input_ids=x).logits[0, len(prompt) - 1:-1].float()
        return torch.log_softmax(logits, -1).gather(
            1, x[0, len(prompt):].to(logits.device).unsqueeze(1)).squeeze(1)

    def _rm_forward(self, messages, action, name="rm"):
        torch = self.torch
        prompt, _ = self._fit(self.codec.prompt_ids(messages), self.codec.target_ids(action))
        x = torch.tensor([prompt + self.codec.target_ids(action)], device=self.device)
        if self.active != name:
            self.use(name)
        h = self.model(input_ids=x, output_hidden_states=True).hidden_states[-1][0, -1]
        head = self.heads[name]
        return head(h.float().to(head.weight.device)).squeeze(-1)

    def rm_score(self, items, name="rm"):
        """Reward-model scalar for each {"messages", "target"}."""
        torch = self.torch
        self.model.eval()
        with torch.no_grad():
            return [float(self._rm_forward(e["messages"], e["target"], name)) for e in items]

    # ---- learning ----
    def start_training(self, name, lr, total_steps, warmup_steps, weight_decay=0.0,
                       max_grad_norm=1.0, scheduler="cosine", grad_checkpointing=False):
        torch = self.torch
        self.use(name)
        self.train_name = name
        self.max_grad_norm = max_grad_norm
        self.opt = torch.optim.AdamW(self.params(name), lr=lr, weight_decay=weight_decay)

        def factor(step):
            if step < warmup_steps:
                return (step + 1) / max(1, warmup_steps)
            if scheduler == "constant":
                return 1.0
            done = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
            if scheduler == "linear":
                return max(0.0, 1.0 - done)
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * done)))

        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, factor)
        if grad_checkpointing and self.base != "tiny":
            self.model.gradient_checkpointing_enable()
            self.model.enable_input_require_grads()

    def _step(self):
        torch = self.torch
        lr = self.sched.get_last_lr()[0]
        norm = float(torch.nn.utils.clip_grad_norm_(self.params(self.train_name),
                                                    self.max_grad_norm))
        self.opt.step()
        self.sched.step()
        self.model.eval()
        return lr, norm

    def _nll(self, messages, target):
        torch = self.torch
        prompt, _ = self._fit(self.codec.prompt_ids(messages), self.codec.target_ids(target))
        tgt = self.codec.target_ids(target)
        x = torch.tensor([prompt + tgt], device=self.device)
        logits = self.model(input_ids=x).logits[0, len(prompt) - 1:-1].float()
        return torch.nn.functional.cross_entropy(
            logits, x[0, len(prompt):].to(logits.device), reduction="sum"), len(tgt)

    def bc_step(self, batch):
        self.use(self.train_name)
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        total = sum(len(self.codec.target_ids(e["target"])) for e in batch)
        nll_sum = 0.0
        for e in batch:
            nll, _ = self._nll(e["messages"], e["target"])
            (nll / total).backward()
            nll_sum += float(nll.detach())
        lr, norm = self._step()
        return {"loss": nll_sum / max(1, total), "tokens": total, "examples": len(batch),
                "grad_norm": norm, "lr": lr}

    def bc_eval(self, items, name="policy"):
        torch = self.torch
        self.use(name)
        self.model.eval()
        nll_sum, tokens = 0.0, 0
        with torch.no_grad():
            for e in items:
                nll, n = self._nll(e["messages"], e["target"])
                nll_sum += float(nll)
                tokens += n
        return nll_sum / max(1, tokens)

    def rm_step(self, batch):
        name = self.train_name
        self.use(name)
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for e in batch:
            loss = (self._rm_forward(e["messages"], e["target"], name) - e["label"]) ** 2
            (loss / len(batch)).backward()
            loss_sum += float(loss.detach())
        lr, norm = self._step()
        return {"loss": loss_sum / len(batch), "examples": len(batch), "grad_norm": norm,
                "lr": lr}

    def grpo_step(self, groups, beta):
        """groups: [(prompt messages, [(completion ids, advantage)])]."""
        torch = self.torch
        cands = [(self.codec.prompt_ids(m), ids, adv) for m, cs in groups for ids, adv in cs]
        self.opt.zero_grad(set_to_none=True)
        if not cands:
            lr, _ = self.sched.get_last_lr()[0], self.sched.step()
            return {"loss": 0.0, "kl": 0.0, "grad_norm": 0.0, "lr": lr, "candidates": 0}
        refs = []
        self.model.eval()
        with torch.no_grad():
            self.use("ref")
            for prompt, ids, _ in cands:
                refs.append(self._token_logprobs(prompt, ids).detach())
        self.use("policy")
        self.model.train()
        loss_sum = kl_sum = 0.0
        for (prompt, ids, adv), ref in zip(cands, refs):
            logp = self._token_logprobs(prompt, ids)
            d = ref - logp
            kl = torch.exp(d) - d - 1
            per_token = -torch.exp(logp - logp.detach()) * adv + beta * kl
            loss = per_token.mean()
            (loss / len(cands)).backward()
            loss_sum += float(loss.detach())
            kl_sum += float(kl.mean().detach())
        lr, norm = self._step()
        return {"loss": loss_sum / len(cands), "kl": kl_sum / len(cands), "grad_norm": norm,
                "lr": lr, "candidates": len(cands)}

    def save(self, name, path, extra=None):
        os.makedirs(path, exist_ok=True)
        tmp = path + ".tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        self.model.save_pretrained(tmp, selected_adapters=[name])
        src = os.path.join(tmp, name) if os.path.isdir(os.path.join(tmp, name)) else tmp
        for f in os.listdir(src):
            if os.path.isfile(os.path.join(src, f)):
                shutil.copy2(os.path.join(src, f), os.path.join(path, f))
        shutil.rmtree(tmp, ignore_errors=True)
        if name in self.heads:
            self.torch.save(self.heads[name].state_dict(), os.path.join(path, HEAD))
        meta = {"base": self.base, "adapter": name, "lora": self.lora.get(name)}
        meta.update(extra or {})
        with open(os.path.join(path, META), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1)


# ------------------------------------------------------------------ through vLLM
class ServedStudent:
    """Policies that only speak, through vLLM (steps 3 and 4). No weights in this process, so
    nothing to train or score."""
    kind, local = "student", True

    def __init__(self, hf):
        """hf: an llm.HFChat whose engine is vLLM, started for adapters."""
        self.hf, self.engine, self.base = hf, hf.engine, hf.name
        self.codec = HFCodec(hf)
        self.paths, self.meta = {}, {}
        self.name = "%s (adapters through vLLM)" % self.base

    def load(self, name, path, trainable=False):
        self.meta[name], self.paths[name] = read_meta(path), path

    def view(self, adapter="policy", name=None):
        return _View(self, adapter, name or "%s + %s" % (self.base, adapter or "no adapter"))

    def base_view(self):
        return self.view(None, "%s (untrained)" % self.base)

    def chat(self, messages, max_tokens=128, temperature=0.8, top_p=0.95, top_k=20, n=1,
             adapter="policy"):
        rows = localmodel.rows_for(self.codec.prompt_ids(messages), n, max_tokens, temperature,
                                   top_p, top_k,
                                   [i for i in self.codec.stop_ids if i is not None])
        out = self.engine.submit(rows, None if adapter is None else self.paths[adapter])
        got = [self.codec.decode(c) for c in out]
        return got * n if len(got) == 1 and n > 1 else got


# ------------------------------------------------------------------ scripted stand-in
class StubStudent:
    """--llm mock. The same methods, no PyTorch, learns nothing."""
    kind, local, base = "stub", False, "mock"

    def __init__(self, args=None):
        from mock_llm import MockChat
        self.backend = MockChat(seed=None)
        self.lora, self.meta, self.heads = {}, {}, {}
        self.active, self.steps = None, 0
        self.name = "scripted stand-in"

    def new(self, name, lora, head=False):
        self.lora[name] = dict(lora)
        if head:
            self.heads[name] = True
        self.active = name

    def load(self, name, path, trainable=True):
        self.meta[name] = read_meta(path)
        self.lora[name] = self.meta[name].get("lora")
        if os.path.exists(os.path.join(path, HEAD)):
            self.heads[name] = True
        self.active = name

    def restore(self, name, path):
        self.load(name, path)

    def drop(self, name):
        self.lora.pop(name, None)
        self.heads.pop(name, None)

    def use(self, name):
        self.active = name

    def n_trainable(self, name="policy"):
        return 0

    def chat(self, messages, adapter="policy", **kw):
        return self.backend.chat(messages, **kw)

    def view(self, adapter="policy", name=None):
        return _View(self, adapter, name or "scripted + %s" % adapter)

    def base_view(self):
        return self.backend

    def sample(self, messages, n, max_tokens, temperature, top_p=1.0, top_k=0,
               adapter="policy"):
        return [(t, None) for t in self.backend.chat(messages, max_tokens=max_tokens,
                                                     temperature=temperature, n=n)]

    def sample_many(self, prompts, n, temperature, top_p=1.0, top_k=0, adapter="policy"):
        return [self.sample(m, n, mt, temperature) for m, mt in prompts]

    def lengths(self, items):
        return [(len(" ".join(m["content"] for m in e["messages"]).split())
                 + len(e["target"].split()), False) for e in items]

    def rm_score(self, items, name="rm"):
        """More for an action that reveals or asks; a little noise; sharper as it trains."""
        out = []
        for e in items:
            reveals = len(re.findall(r"PF\d+", e["target"]))
            asks = "?" in e["target"] or "need" in e["target"]
            noise = (sum(map(ord, e["target"][:40])) % 7) / 70
            out.append(min(1.0, 0.1 + 0.15 * reveals + 0.1 * asks + noise))
        return out

    def start_training(self, name, lr, total_steps, warmup_steps, *a, **k):
        self.train_name, self.lr, self.total, self.warm, self.steps = (
            name, lr, total_steps, warmup_steps, 0)

    def _lr(self):
        return self.lr * min(1.0, (self.steps + 1) / max(1, self.warm))

    def bc_step(self, batch):
        self.steps += 1
        return {"loss": 0.4 + 2.0 / (1.0 + 0.3 * self.steps), "tokens": 40 * len(batch),
                "examples": len(batch), "grad_norm": 1.0, "lr": self._lr()}

    def bc_eval(self, items, name="policy"):
        return 0.5 + 2.0 / (1.0 + 0.3 * self.steps) + 0.002 * self.steps

    def rm_step(self, batch):
        self.steps += 1
        return {"loss": 0.02 + 0.2 / (1.0 + 0.05 * self.steps), "examples": len(batch),
                "grad_norm": 1.0, "lr": self._lr()}

    def grpo_step(self, groups, beta):
        self.steps += 1
        n = sum(len(cs) for _, cs in groups)
        return {"loss": 0.0, "kl": 0.001 * self.steps, "grad_norm": 1.0 if n else 0.0,
                "lr": self._lr(), "candidates": n}

    def save(self, name, path, extra=None):
        os.makedirs(path, exist_ok=True)
        if name in self.heads:
            with open(os.path.join(path, HEAD), "w") as f:
                f.write("scripted")
        meta = {"base": "mock", "adapter": name, "lora": self.lora.get(name)}
        meta.update(extra or {})
        with open(os.path.join(path, META), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1)


# ------------------------------------------------------------------ construction
def read_meta(checkpoint):
    path = os.path.join(checkpoint, META)
    if not os.path.exists(path):
        raise SystemExit("%s is not a checkpoint of this baseline (no %s)" % (checkpoint, META))
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def make(base, args, hf=None, lora_rank=0):
    """The base model with no adapter yet ("mock" -> the scripted stand-in). lora_rank: the
    adapters it will only SPEAK through have this rank, so vLLM may run it."""
    if base == "mock":
        return StubStudent(args)
    if base.startswith("api:"):
        raise SystemExit("a served model cannot be trained or carry adapters: give --llm "
                         "a Hugging Face id or a local folder")
    if lora_rank and base != "tiny" and hf is None:
        hf = llm_mod.HFChat(base, args.llm_dtype, args.llm_device_map, lora_rank=lora_rank)
        if hf.model is None:
            return ServedStudent(hf)
    return Student(base, args, hf=hf)


def load_policy(checkpoint, args):
    """A student whose "policy" adapter is the checkpoint's; base read from it."""
    meta = read_meta(checkpoint)
    s = make(meta["base"], args, lora_rank=(meta.get("lora") or {}).get("r", 0))
    s.load("policy", checkpoint)
    return s
