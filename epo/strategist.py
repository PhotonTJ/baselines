"""LLM_s, the strategist: the one model EPO trains.

Three kinds, one interface (`propose(messages) -> reply text`):

    ChatStrategist     the UNTRAINED strategist: any chat model (local, served, mock)
                       asked with the strategist's prompt. Used for round-1 collection
                       and for the "--policy base" row. When it is the same model as the
                       dialogue model, the same weights in memory serve both.
    TrainedStrategist  a causal LM with LoRA adapters (default) or fully fine-tuned.
                       Writes strategies, and learns from them (start_training /
                       train_step / save). Needs PyTorch.
    StubStrategist     a scripted stand-in with the same methods, for the smoke test on
                       a machine without PyTorch. Learns nothing.

THE LOSS is the authors' `reward_weighted_loss` (LLaMA-Factory/src/llamafactory/train/sft/
trainer.py), for a batch B of meetings:

    loss = (1/|B|) * sum over meetings (1/T) * sum over strategies t  A_t * NLL_t
    NLL_t = mean over the tokens of strategy t (end-of-turn token included) of
            -log p(token | the strategist's conversation up to that strategy)

A_t > 0 makes strategy t more likely, A_t < 0 (possible when step 2 subtracts a baseline)
makes it less likely. train_step reports the NLL of the two groups separately: the first
should fall and the second rise. Pushing likelihood DOWN has no floor, so a learning rate
that is too high shows up as the second number running away and the strategies turning
to noise; step 3 checks for that when it chooses between learning rates.

The authors score a whole trajectory in one forward pass over the multi-turn chat. Here
each strategy is scored in its own forward pass, on exactly the prompt the strategist saw
when it wrote that strategy. For a chat template in which a conversation is a plain
concatenation of its turns (Llama-3) the two are the same number; for Qwen3, whose
template treats the turn being generated differently from past turns (the empty <think>
block), only the per-strategy form trains on what is seen at generation time.

MEMORY. With LoRA and --strategist equal to --llm (a local model), the adapters are
attached to the dialogue model's own weights and switched off whenever it speaks as the
chair or an advisor: one copy of the model is loaded, not two.
"""
import json
import math
import os
import re
import threading

import llm as llm_mod
import localmodel

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
META = "strategist.json"


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


# ------------------------------------------------------------------ untrained
class ChatStrategist:
    kind = "base"

    def __init__(self, backend, temperature, max_tokens):
        self.backend = backend
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.label = "untrained (%s)" % getattr(backend, "name", "?")

    def propose(self, messages):
        # temperature only, as the authors sample (no top-p / top-k cut)
        return self.backend.chat(messages, max_tokens=self.max_tokens,
                                 temperature=self.temperature, top_p=1.0, top_k=0, n=1)[0]


# ------------------------------------------------------------------ text <-> tokens
class HFCodec:
    """Prompt and target token ids through a Hugging Face tokenizer's chat template."""

    def __init__(self, tok):
        self.tok = tok
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        self.end_id = self._end_of_turn()
        self.stop_ids = sorted({i for i in (self.end_id, tok.eos_token_id) if i is not None})

    def _render(self, messages):
        try:
            return self.tok.apply_chat_template(messages, tokenize=False,
                                                add_generation_prompt=True,
                                                enable_thinking=False)
        except TypeError:
            return self.tok.apply_chat_template(messages, tokenize=False,
                                                add_generation_prompt=True)

    def _end_of_turn(self):
        """The token the template puts after an assistant turn (<|im_end|>, <|eot_id|>,
        ...). It is part of every training target, so the strategist learns to stop."""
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
        return list(self.tok(self._render(messages), add_special_tokens=False)["input_ids"])

    def target_ids(self, text):
        return list(self.tok(text, add_special_tokens=False)["input_ids"]) + [self.end_id]

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True)


class ByteCodec:
    """For --strategist tiny: bytes as tokens, a trivial chat format. Smoke tests only."""
    pad_id, bos_id, end_id, vocab = 256, 257, 258, 259
    stop_ids = [258]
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
        max_position_embeddings=4096, pad_token_id=ByteCodec.pad_id,
        bos_token_id=ByteCodec.bos_id, eos_token_id=ByteCodec.end_id))
    torch.random.set_rng_state(state)
    return model


# ------------------------------------------------------------------ trained
class TrainedStrategist:
    kind = "trained"

    def __init__(self, base, tuning, args, llm=None, checkpoint=None):
        """base: a Hugging Face id / folder, or "tiny". tuning: "lora" | "full".
        checkpoint: a folder written by save(), or None for a fresh strategist.
        llm: the dialogue model; its weights are shared when that is possible."""
        import torch
        self.torch = torch
        self.base, self.tuning = base, tuning
        self.temperature = args.strategy_temperature
        self.max_tokens = args.strategy_max_tokens
        self.shared = False
        self.truncated = 0
        self.lora = {"r": args.lora_r, "alpha": args.lora_alpha,
                     "dropout": args.lora_dropout}
        if checkpoint:
            with open(os.path.join(checkpoint, META), encoding="utf-8") as f:
                self.lora = json.load(f).get("lora", self.lora)

        if base == "tiny":
            self.codec = ByteCodec()
            model = _tiny_model(torch)
            if tuning == "full" and checkpoint:
                model.load_state_dict(torch.load(os.path.join(checkpoint, "tiny.pt"),
                                                 map_location="cpu"))
        elif tuning == "lora" and llm is not None and llm_mod.is_local(llm) \
                and llm.name == base:
            model, self.shared = llm.model, True            # one copy in memory
            self.codec = HFCodec(llm.tok)
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            source = checkpoint if (tuning == "full" and checkpoint) else base
            tok = localmodel.load(AutoTokenizer, source)
            # Full fine-tuning keeps float32 master weights (an update of lr 1e-6 is
            # below bfloat16's resolution and would be rounded away); the forward pass
            # then runs in bfloat16 under autocast, as the authors' config does.
            dtype = torch.float32 if tuning == "full" else getattr(torch, args.strategist_dtype)
            model = localmodel.load(
                AutoModelForCausalLM, source, torch_dtype=dtype,
                device_map=localmodel.placement(args.strategist_device_map))
            self.codec = HFCodec(tok)

        # shared weights share the dialogue model's queue (localmodel.py)
        self.engine = llm.engine if self.shared \
            else localmodel.Engine(torch, self.codec.pad_id, threading.Lock())

        if tuning == "lora":
            try:
                from peft import LoraConfig, PeftModel, get_peft_model
            except ImportError:
                raise SystemExit("--tuning lora needs the peft package: pip install peft")
            if checkpoint:
                model = PeftModel.from_pretrained(model, checkpoint, is_trainable=True)
            else:
                model = get_peft_model(model, LoraConfig(
                    r=self.lora["r"], lora_alpha=self.lora["alpha"],
                    lora_dropout=self.lora["dropout"], bias="none",
                    task_type="CAUSAL_LM", target_modules=list(LORA_TARGETS)))
            for p in model.parameters():
                if p.requires_grad:             # adapters in float32 whatever the base is
                    p.data = p.data.float()
            if self.shared:
                llm.without_adapter = model.disable_adapter
        self.model = model
        self.model.eval()
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.amp = tuning == "full" and base != "tiny" and torch.cuda.is_available()
        self.opt = self.sched = None
        self.label = "%s %s (%s)%s" % ("trained" if checkpoint else "fresh", tuning, base,
                                       ", weights shared with the dialogue model"
                                       if self.shared else "")

    @property
    def device(self):
        return next(self.model.parameters()).device

    def n_trainable(self):
        return sum(p.numel() for p in self.params)

    # ---- writing a strategy ----
    def propose(self, messages):
        rows = localmodel.rows_for(self.codec.prompt_ids(messages), 1, self.max_tokens,
                                   self.temperature, 1.0, 0, self.codec.stop_ids)
        return self.codec.decode(self.engine.submit(rows, self.model, "adapter")[0])

    # ---- learning ----
    def start_training(self, lr, total_steps, warmup_steps, weight_decay, max_grad_norm,
                       cutoff_len, scheduler="cosine", grad_checkpointing=False,
                       negative_nll_cap=None):
        torch = self.torch
        self.cutoff = cutoff_len
        self.neg_cap = negative_nll_cap
        self.max_grad_norm = max_grad_norm
        self.opt = torch.optim.AdamW(self.params, lr=lr, weight_decay=weight_decay)

        def factor(step):                       # the schedule of the authors' config
            if step < warmup_steps:
                return step / max(1, warmup_steps)
            if scheduler == "constant":
                return 1.0
            done = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, done))))

        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, factor)
        if grad_checkpointing and self.base != "tiny":
            self.model.gradient_checkpointing_enable()
            if self.tuning == "lora":           # otherwise no gradient reaches the adapters
                self.model.enable_input_require_grads()

    def nll(self, messages, target_text):
        """Mean negative log-likelihood of one strategy given the conversation before it."""
        torch = self.torch
        prompt = self.codec.prompt_ids(messages)
        target = self.codec.target_ids(target_text)
        room = max(1, self.cutoff - len(target))
        if len(prompt) > room:                  # keep the most recent part of the meeting
            prompt = prompt[-room:]
            self.truncated += 1
        x = torch.tensor([prompt + target], device=self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            logits = self.model(input_ids=x).logits
        # position i predicts token i+1: the target starts at len(prompt)
        logits = logits[0, len(prompt) - 1:-1].float()
        return torch.nn.functional.cross_entropy(logits, x[0, len(prompt):].to(logits.device))

    def train_step(self, batch):
        """One optimiser step on a batch of meetings.
        batch: [{"T": strategies in the meeting, "examples": [(messages, target, A_t)]}]"""
        torch = self.torch
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        loss_sum, at_cap = 0.0, 0
        nll = {"up": [], "down": []}            # weight > 0: made likelier; < 0: less likely
        for item in batch:
            for messages, target, weight in item["examples"]:
                if not weight:
                    continue                    # contributes nothing to the gradient
                value = self.nll(messages, target)
                if weight < 0 and self.neg_cap and float(value.detach()) > self.neg_cap:
                    at_cap += 1                 # already very unlikely: stop pushing
                    nll["down"].append(float(value.detach()))
                    continue
                loss = weight * value / (item["T"] * len(batch))
                loss.backward()
                loss_sum += float(loss.detach())
                nll["up" if weight > 0 else "down"].append(float(value.detach()))
        n = len(nll["up"]) + len(nll["down"]) - at_cap
        grad_norm = None
        lr = self.sched.get_last_lr()[0]
        if n:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(self.params, self.max_grad_norm))
            self.opt.step()
        self.sched.step()
        self.model.eval()
        return {"loss": loss_sum, "examples": n, "grad_norm": grad_norm, "lr": lr,
                "negative_at_cap": at_cap,
                "nll": _mean(nll["up"] + nll["down"]),
                "nll_positive_weight": _mean(nll["up"]),
                "nll_negative_weight": _mean(nll["down"])}

    def snapshot(self):
        """The trainable weights as they are now (LoRA: the adapters, which are small)."""
        return [p.detach().clone() for p in self.params]

    def restore(self, snapshot):
        with self.torch.no_grad():
            for p, saved in zip(self.params, snapshot):
                p.copy_(saved)
        self.opt = self.sched = None

    def save(self, path, extra=None):
        os.makedirs(path, exist_ok=True)
        if self.base == "tiny" and self.tuning == "full":
            self.torch.save(self.model.state_dict(), os.path.join(path, "tiny.pt"))
        else:
            self.model.save_pretrained(path)    # LoRA: the adapters only
            if self.tuning == "full":
                self.codec.tok.save_pretrained(path)
        meta = {"base": self.base, "tuning": self.tuning, "lora": self.lora}
        meta.update(extra or {})
        with open(os.path.join(path, META), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1)


# ------------------------------------------------------------------ through vLLM
class ServedStrategist:
    """A trained LoRA strategist that only writes strategies (steps 1 and 4), through the
    vLLM that also runs the dialogue model."""
    kind, tuning, shared, truncated = "trained", "lora", True, 0

    def __init__(self, llm, args, checkpoint):
        self.engine, self.codec, self.checkpoint = llm.engine, HFCodec(llm.tok), checkpoint
        self.base = llm.name
        self.temperature = args.strategy_temperature
        self.max_tokens = args.strategy_max_tokens
        self.label = "trained lora (%s), weights shared with the dialogue model" % self.base

    def propose(self, messages):
        rows = localmodel.rows_for(self.codec.prompt_ids(messages), 1, self.max_tokens,
                                   self.temperature, 1.0, 0, self.codec.stop_ids)
        return self.codec.decode(self.engine.submit(rows, self.checkpoint)[0])


# ------------------------------------------------------------------ scripted stand-in
class StubStrategist:
    """--strategist mock. Same methods as TrainedStrategist, no PyTorch, learns nothing:
    its "loss" is a made-up number that only lets the plots and logs be exercised."""
    kind = "stub"
    base, tuning, shared, truncated = "mock", "none", False, 0

    def __init__(self, args, checkpoint=None):
        from mock_llm import MockChat
        self.backend = MockChat(seed=7)
        self.max_tokens = args.strategy_max_tokens
        self.steps = 0
        self.label = "scripted stand-in%s" % (" (from %s)" % checkpoint if checkpoint else "")

    def n_trainable(self):
        return 0

    def propose(self, messages):
        return self.backend.chat(messages, max_tokens=self.max_tokens)[0]

    def start_training(self, lr, total_steps, warmup_steps, *a, **k):
        self.lr, self.total, self.warm = lr, total_steps, warmup_steps

    def train_step(self, batch):
        weights = [w for item in batch for _, _, w in item["examples"] if w]
        self.steps += 1
        nll = 3.0 / (1.0 + 0.2 * self.steps)
        return {"loss": nll * sum(weights) / max(1, len(batch)) / 3, "nll": nll,
                "nll_positive_weight": nll if any(w > 0 for w in weights) else None,
                "nll_negative_weight": 6.0 - nll if any(w < 0 for w in weights) else None,
                "examples": len(weights), "grad_norm": 1.0,
                "lr": self.lr * min(1.0, self.steps / max(1, self.warm))}

    def snapshot(self):
        return None

    def restore(self, snapshot):
        self.steps = 0

    def save(self, path, extra=None):
        os.makedirs(path, exist_ok=True)
        meta = {"base": "mock", "tuning": "none"}
        meta.update(extra or {})
        with open(os.path.join(path, META), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1)


# ------------------------------------------------------------------ construction
def untrained(spec, args, llm=None):
    """The strategist before any training."""
    if spec == "mock":
        return StubStrategist(args)
    if spec == "tiny":
        return TrainedStrategist("tiny", args.tuning, args)
    # the same model as the dialogue model: use the copy that is already loaded
    same = llm is not None and spec == args.llm
    backend = llm if same else llm_mod.make_llm(spec, args.strategist_dtype,
                                                args.strategist_device_map)
    return ChatStrategist(backend, args.strategy_temperature, args.strategy_max_tokens)


def trainable(spec, args, llm=None, init=None):
    """A strategist that can be trained: fresh, or continued from the checkpoint `init`."""
    if spec == "mock":
        return StubStrategist(args, init)
    if spec.startswith("api:"):
        raise SystemExit("a served model cannot be trained here: give --strategist a "
                         "Hugging Face id or a local folder")
    tuning = args.tuning
    if init:
        meta = read_meta(init)
        if meta["base"] != spec or meta["tuning"] != tuning:
            raise SystemExit("cannot continue from %s: it is a %s/%s strategist, this run "
                             "asks for %s/%s" % (init, meta["base"], meta["tuning"],
                                                 spec, tuning))
    return TrainedStrategist(spec, tuning, args, llm=llm, checkpoint=init)


def engine_for(checkpoint, args):
    """What the dialogue model has to be started with, so that `checkpoint` (None: an
    untrained strategist) can speak through it: keywords for llm.make_llm."""
    if checkpoint is None:
        return {"weights": not localmodel.one_model(args.llm, args.strategist)}
    meta = read_meta(checkpoint)
    if meta["base"] in ("mock", "tiny"):
        return {}
    if meta["tuning"] != "lora" or meta["base"] != args.llm:
        return {"weights": True}                # a second model beside the dialogue model
    return {"lora_rank": meta["lora"]["r"]}


def read_meta(checkpoint):
    path = os.path.join(checkpoint, META)
    if not os.path.exists(path):
        raise SystemExit("%s is not a strategist checkpoint (no %s)" % (checkpoint, META))
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load(checkpoint, args, llm=None):
    """A trained strategist from a folder written by save(). The base model and the kind
    of tuning are read from the checkpoint, not from the command line."""
    meta = read_meta(checkpoint)
    if meta["base"] == "mock":
        return StubStrategist(args, checkpoint)
    if meta["tuning"] == "lora" and llm_mod.is_local(llm) and llm.name == meta["base"] \
            and llm.model is None:
        return ServedStrategist(llm, args, checkpoint)
    return TrainedStrategist(meta["base"], meta["tuning"], args, llm=llm,
                             checkpoint=checkpoint)
