"""opd.py - the ROUTER (chair): one base + one LoRA, two heads.

    next speaker   GRPO on R_group. The model scores the agents that can be chosen and one is
                   sampled from those scores, so an invalid pick cannot happen.
    notes          GRPO on the notes' own score (4 updates from the same state), plus
                   on-policy distillation (OPD) from the privileged teacher.

OPD: the student is the router with its adapter ON and the normal (blind) prompt. The teacher
is the SAME base with the adapter OFF and a prompt that also lists every private fact, its
owner and whether it is revealed, under a rule that forbids hinting at any unrevealed fact.
Both score the student's own tokens; the loss is the per-token forward KL(teacher || student),
TTPO-weighted (w = H + D - H*D), clipped at KL_CLIP, on updates with positive advantage only.
"""

from __future__ import annotations

import contextlib
import os

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoTokenizer

import config
import prompts
import rl
import ttpo

OPD_CFG = config.ROUTER
ROUTE_PREFIX = '{"next_agent": "A'      # the choice is the digit that follows (ids are A1..A9)


_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


# ============================================================
# ROUTER LM
# ============================================================

class RouterLM:
    """One base + one LoRA. Student = adapter on. Teacher = adapter off + privileged prompt."""

    def __init__(self, cfg=OPD_CFG, adapter_path=None, train=True):
        self.cfg = cfg
        dev = cfg.DEVICE
        if "cuda" in str(dev) and not torch.cuda.is_available():
            print("[router] CUDA unavailable -> cpu", flush=True)
            dev = "cpu"
        self.device = dev
        self.calls = 0

        print("[router] loading {} -> {}".format(cfg.MODEL, dev), flush=True)
        self.tok = AutoTokenizer.from_pretrained(cfg.MODEL, trust_remote_code=True)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "right"   # chat_ids_batch flips to left per call
        dtype = _DTYPES[cfg.DTYPE] if dev != "cpu" else torch.float32
        base = rl.load_base_lm(cfg.MODEL, dtype, dev, "router")
        targets = rl.resolve_lora_targets(base, cfg.LORA_TARGETS, "router")

        if adapter_path:
            self.model = PeftModel.from_pretrained(base, adapter_path, is_trainable=train)
            print("[router] adapter loaded from {}".format(adapter_path), flush=True)
        else:
            self.model = get_peft_model(base, LoraConfig(
                r=cfg.LORA_R, lora_alpha=cfg.LORA_ALPHA, lora_dropout=cfg.LORA_DROPOUT,
                bias="none", task_type="CAUSAL_LM",
                target_modules=targets))

        if train and cfg.GRAD_CHECKPOINT and "cuda" in str(dev):
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            self.model.enable_input_require_grads()

        # Gradient checkpointing and a KV cache are mutually exclusive, and transformers
        # says so with a warning on every training forward. We never want a cache in the
        # update pass, so declare it once here rather than being told. generate() passes
        # use_cache=True explicitly and that kwarg wins, so ROLLOUT IS STILL CACHED -
        # which matters: an uncached decode re-runs the whole prompt per token and would
        # make a 2.5k-token route call quadratic.
        try:
            self.model.config.use_cache = False
            if hasattr(self.model, "base_model"):
                self.model.base_model.model.config.use_cache = False
        except AttributeError:
            pass

        self.model.train() if train else self.model.eval()
        n_tr = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print("[router] trainable params: {:,}  (thinking={})".format(
            n_tr, cfg.ENABLE_THINKING), flush=True)

    # ---------- adapter control ----------

    @contextlib.contextmanager
    def base_mode(self):
        """Adapter OFF: the raw base model.

        Two uses, same mechanism:
          + a PRIVILEGED prompt -> the teacher (training). Stationary by construction,
            since nothing inside this context is trainable.
          + a BLIND prompt      -> the vanilla arm (eval). LoRA's B is zero-initialised,
            so adapter-off IS mathematically the untrained model - no second load needed.
        """
        with self.model.disable_adapter():
            yield

    # training reads better as teacher_mode; eval reads better as base_mode
    teacher_mode = base_mode

    # ---------- tokenisation ----------

    def prompt_ids(self, system, user):
        """Chat template with thinking forced off. Applied identically to the student and
        teacher prompts - if these two diverged in templating, the per-token KL would be
        comparing different token grids."""
        msgs = [{"role": "system", "content": system},
                {"role": "user", "content": user}]
        try:
            text = self.tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True,
                enable_thinking=self.cfg.ENABLE_THINKING)
        except TypeError:
            # tokenizer predates the enable_thinking kwarg (e.g. Qwen2.5)
            text = self.tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True)
        enc = self.tok(text, return_tensors="pt", truncation=True,
                       max_length=self.cfg.MAX_SEQ_LEN)
        return enc["input_ids"][0]

    # ---------- sampling (the student policy) ----------

    def chat_ids_batch(self, system, users, max_new_tokens, temperature=None):
        """N prompts -> N (text, completion_ids). One batched decode. See
        rl.AgentLM.generate_batch for why this is the whole speedup.

        The per-sequence completion ids are trimmed at the first pad/eos, because OPD
        scores exactly the tokens the student produced and a trailing run of PAD would be
        distilled as if it were content.
        """
        msgs = [[{"role": "system", "content": system},
                 {"role": "user", "content": u}] for u in users]
        texts = []
        for m in msgs:
            try:
                texts.append(self.tok.apply_chat_template(
                    m, tokenize=False, add_generation_prompt=True,
                    enable_thinking=self.cfg.ENABLE_THINKING))
            except TypeError:
                texts.append(self.tok.apply_chat_template(
                    m, tokenize=False, add_generation_prompt=True))

        prev_side = self.tok.padding_side
        self.tok.padding_side = "left"
        try:
            enc = self.tok(texts, return_tensors="pt", padding=True, truncation=True,
                           max_length=self.cfg.MAX_SEQ_LEN,
                           add_special_tokens=False).to(self.device)
        finally:
            self.tok.padding_side = prev_side
        self.calls += len(users)

        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                out = self.model.generate(
                    **enc, max_new_tokens=max_new_tokens,
                    do_sample=(temperature or self.cfg.TEMPERATURE) > 0,
                    temperature=max(temperature or self.cfg.TEMPERATURE, 1e-4),
                    top_p=self.cfg.TOP_P, top_k=self.cfg.TOP_K,
                    use_cache=True, pad_token_id=self.tok.pad_token_id)
        finally:
            self.model.train(was_training)

        n_prompt = enc["input_ids"].shape[1]
        eos, pad = self.tok.eos_token_id, self.tok.pad_token_id
        res = []
        for row in out:
            new_ids = row[n_prompt:]
            keep = new_ids.shape[0]
            for j in range(new_ids.shape[0]):
                v = int(new_ids[j])
                if v == eos or (pad is not None and v == pad):
                    keep = j
                    break
            trimmed = new_ids[:keep]
            res.append((self.tok.decode(trimmed, skip_special_tokens=True),
                        trimmed.detach().cpu()))
        return res

    # ---------- next speaker: a choice among the valid agents ----------

    def _digit_ids(self, agent_ids):
        out = []
        for a in agent_ids:
            ids = self.tok(a[1:], add_special_tokens=False).input_ids
            if a[0] != "A" or len(ids) != 1:
                raise ValueError("agent id {!r} is not A + one token".format(a))
            out.append(ids[0])
        return out

    def render(self, system, user):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        try:
            return self.tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True,
                enable_thinking=self.cfg.ENABLE_THINKING)
        except TypeError:
            return self.tok.apply_chat_template(msgs, tokenize=False,
                                                add_generation_prompt=True)

    def _next_logits(self, texts):
        """Logits of the token after each text. LEFT padding, with explicit positions:
        generate() derives them from the mask, a plain forward does not."""
        prev, self.tok.padding_side = self.tok.padding_side, "left"
        try:
            enc = self.tok(texts, return_tensors="pt", padding=True,
                           add_special_tokens=False).to(self.device)
        finally:
            self.tok.padding_side = prev
        if enc["input_ids"].shape[1] > self.cfg.MAX_SEQ_LEN:
            raise ValueError("route prompt longer than MAX_SEQ_LEN")
        pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
        out = self.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                         position_ids=pos, logits_to_keep=1)
        return out.logits[:, -1, :]

    def choose_batch(self, users, options):
        """One forward pass. users[i] may pick any of options[i]; returns the picks, sampled
        at TEMPERATURE from the model's scores over exactly those options."""
        self.calls += len(users)
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                logits = self._next_logits(
                    [self.render(prompts.SYS_ROUTER, u) + ROUTE_PREFIX for u in users])
        finally:
            self.model.train(was_training)
        picks = []
        for row, opts in zip(logits, options):
            lg = row[self._digit_ids(opts)].float() / max(self.cfg.TEMPERATURE, 1e-4)
            picks.append(opts[int(torch.multinomial(F.softmax(lg, dim=-1), 1))])
        return picks

    def choice_logprob(self, user, options, chosen):
        """log pi(chosen | options), with grad, as a 1-element tensor."""
        logits = self._next_logits([self.render(prompts.SYS_ROUTER, user) + ROUTE_PREFIX])[0]
        lp = F.log_softmax(logits[self._digit_ids(options)].float(), dim=-1)
        return lp[options.index(chosen)].reshape(1)

    # ---------- notes ----------

    def write_batch(self, users, max_tokens, temperature=None):
        """N notes prompts -> N (text, completion ids)."""
        return self.chat_ids_batch(prompts.SYS_ROUTER, users, max_tokens, temperature)

    def completion_logprobs(self, user, completion_ids):
        """(log pi, entropy) per token of a sampled completion, under the student, with grad.
        None if it is empty or too long."""
        L = 0 if completion_ids is None else len(completion_ids)
        if not L:
            return None
        ids = torch.cat([self.prompt_ids(prompts.SYS_ROUTER, user),
                         completion_ids.cpu()]).unsqueeze(0).to(self.device)
        if ids.shape[1] > self.cfg.MAX_TRAIN_LEN:
            return None
        logits = _completion_logits(self.model, ids, L)[:, -L:, :].float()
        lp = F.log_softmax(logits, dim=-1)
        with torch.no_grad():
            ent = -(lp.exp() * lp).sum(-1).squeeze(0)
        return lp.gather(-1, ids[:, -L:].unsqueeze(-1)).squeeze(-1).squeeze(0), ent

    # ---------- io ----------

    def release(self):
        # empty_cache() frees the CURRENT device's cached blocks. Without the device
        # context this is a silent no-op whenever the model does not live on cuda:0,
        # and the rollout/update fragmentation fix quietly stops working.
        if "cuda" in str(self.device):
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()

    def save(self, path):
        os.makedirs(path, exist_ok=True)
        self.model.save_pretrained(path)
        self.tok.save_pretrained(path)


# ============================================================
# LOSS
# ============================================================

def _completion_logits(model, input_ids, n_keep):
    """Logits over the completion span only. Projecting all ~3k prompt positions to a
    152k vocab is what blew up memory in the previous run."""
    am = torch.ones_like(input_ids)
    try:
        out = model(input_ids=input_ids, attention_mask=am, logits_to_keep=n_keep + 1)
        return out.logits[:, :-1, :]
    except TypeError:
        pass
    try:
        out = model(input_ids=input_ids, attention_mask=am, num_logits_to_keep=n_keep + 1)
        return out.logits[:, :-1, :]
    except TypeError:
        out = model(input_ids=input_ids, attention_mask=am)
        return out.logits[:, -(n_keep + 1):-1, :]


def _distil_loss(s_logits, t_logits, cfg):
    """Per-token distillation loss between the student and the privileged teacher.

    Returns (summed_loss, mean_weight). Chunked over the sequence: a full [1, L, 152k]
    float32 softmax at L=320 is ~195MB per tensor and we need four live at once.

    DIRECTION (cfg.KL_DIRECTION)

      "forward"  KL(teacher || student)   mass-covering. TTPO's positive branch, and its
                 ablation puts it clearly ahead on the samples that already did well
                 (46.7 vs 43.9 for all-FKL, 37.2 for the reversed assignment).
      "reverse"  KL(student || teacher)   mode-seeking. What check/OPD_check_one ran.

    Forward is the default here because our own numbers show the reverse-KL failure
    signature: check_one's insight_coverage_final reached only 0.191 - the trained insight
    named the schema slots almost perfectly (slot_frac 0.984) but covered under a fifth of
    the facts actually on the record. That is mode collapse onto the skeleton of a slot
    table. A mass-covering objective is the direct fix, and the insight is exactly the
    kind of output that wants coverage: a table that must mention every UNKNOWN slot, not
    the single most probable sentence. Set "reverse" to reproduce check_one exactly.

    TOKEN WEIGHTING (cfg.TOKEN_WEIGHTING)

    TTPO eq. 4. Down-weights positions where the student is already confident AND already
    agrees - the JSON skeleton, the slot names, the punctuation. check_one spent ~90
    optimiser steps and roughly fourteen hours driving its KL from 0.076 to 0.055 on
    exactly those tokens while its task metric went nowhere; this is what stops that.
    """
    total = s_logits.new_zeros(())
    w_sum, n_tok = 0.0, 0
    n = s_logits.shape[1]
    fwd = (cfg.KL_DIRECTION == "forward")

    for i in range(0, n, cfg.KL_CHUNK):
        s = s_logits[:, i:i + cfg.KL_CHUNK, :].float() / cfg.KL_TEMP
        t = t_logits[:, i:i + cfg.KL_CHUNK, :].float() / cfg.KL_TEMP
        ls = F.log_softmax(s, dim=-1)
        lt = F.log_softmax(t, dim=-1)

        if fwd:
            # KL(t || s): the teacher's mass is the reference, so every token the teacher
            # would emit has to be covered by the student.
            kl = (lt.exp() * (lt - ls)).sum(-1)
        else:
            kl = (ls.exp() * (ls - lt)).sum(-1)

        if cfg.TOKEN_WEIGHTING:
            with torch.no_grad():
                h = -(ls.exp() * ls).sum(-1)            # student entropy H(t)
                w = ttpo.distil_weights(h.squeeze(0), kl.squeeze(0).detach())
            kl = kl * w.unsqueeze(0)
            w_sum += float(w.sum())
        else:
            w_sum += float(kl.shape[-1])

        if cfg.KL_CLIP:
            kl = kl.clamp(max=cfg.KL_CLIP)
        total = total + kl.sum()
        n_tok += kl.shape[-1]

    return total, (w_sum / n_tok if n_tok else 0.0)


def step_loss(lm: RouterLM, rec: dict, cfg=OPD_CFG):
    """One recorded router call -> (summed KL over its tokens, token count).

    The student and teacher prompts differ in LENGTH (the teacher carries the privileged
    block), so the two forward passes are aligned from the RIGHT: the last L positions
    are the completion in both cases.
    """
    comp = rec["completion_ids"]
    if comp is None or len(comp) == 0 or rec["teacher_prompt"] is None:
        return None, 0
    comp = comp.to(lm.device)
    L = comp.shape[0]

    s_ids = lm.prompt_ids(prompts.SYS_ROUTER, rec["student_prompt"]).to(lm.device)
    t_ids = lm.prompt_ids(prompts.SYS_ROUTER, rec["teacher_prompt"]).to(lm.device)
    s_in = torch.cat([s_ids, comp]).unsqueeze(0)
    t_in = torch.cat([t_ids, comp]).unsqueeze(0)
    if s_in.shape[1] > cfg.MAX_TRAIN_LEN or t_in.shape[1] > cfg.MAX_TRAIN_LEN:
        return None, 0

    with torch.no_grad(), lm.teacher_mode():
        t_logits = _completion_logits(lm.model, t_in, L)
    s_logits = _completion_logits(lm.model, s_in, L)
    # If logits_to_keep was silently ignored these are full-sequence and misaligned.
    if s_logits.shape[1] != L or t_logits.shape[1] != L:
        s_logits = s_logits[:, -L:, :]
        t_logits = t_logits[:, -L:, :]

    loss, mean_w = _distil_loss(s_logits, t_logits, cfg)
    rec["_mean_token_weight"] = mean_w
    return loss, L


def keep_step(rec: dict, cfg=OPD_CFG) -> bool:
    """Cheap gates. Nothing here costs an extra generation."""
    return (rec["completion_ids"] is not None and len(rec["completion_ids"]) > 0
            and rec["teacher_prompt"] is not None
            and (not cfg.POSITIVE_ONLY or rec.get("_advantage", 0.0) > 0))
