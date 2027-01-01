"""rl.py - the participant model, the reward, and the GRPO estimator.

The model plumbing (LoRA discovery, span log-probs) is ICLR's. E6: AgentLM holds two LoRAs on
one base, and the reward is split into R_DM (one settlement) and R_group (config.REWARD).

    L = - (1/N) * sum_spans  A_rollout * mean_t log pi(y_t | y_<t, s)

One advantage per rollout, shared by every span the rollout produced. A single inner pass
means theta == theta_old, so there is no importance ratio, no clip and no reference model.
"""

from __future__ import annotations

import contextlib
import os
from typing import Tuple

import config

RL_CFG = config.AGENT       # model, LoRA, sampling, learning rate, credit span
GRPO_CFG = config.GRPO      # group size, estimator, ADV_EPS, ADV_CLIP


# ============================================================
# MODEL PLUMBING  (unchanged from ICLR)
# ============================================================

def discover_lora_targets(model, exclude=("lm_head", "embed", "visual", "vision",
                                          "patch_embed", "merger")):
    """Every nn.Linear basename actually present in the model.

    Hardcoding ["q_proj","k_proj","v_proj","o_proj"] silently UNDER-ATTACHES on a hybrid
    stack. Qwen3.5 interleaves three Gated-DeltaNet (`linear_attention`) layers for every
    one full-attention layer, and the DeltaNet blocks have no q_proj/k_proj/v_proj/o_proj
    whatsoever - so that list would reach roughly a quarter of the layers, raise nothing,
    and quietly train with a quarter of the intended capacity.

    On a plain Qwen2.5/Qwen3 dense model this returns exactly
    {q,k,v,o,gate,up,down}_proj, i.e. the check_one recipe, unchanged.

    Returns (sorted_names, {name: how_many_layers_have_it}).
    """
    import torch.nn as nn
    counts = {}
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if any(x in name for x in exclude):
            continue
        base = name.rsplit(".", 1)[-1]
        counts[base] = counts.get(base, 0) + 1
    return sorted(counts), counts


def resolve_lora_targets(model, cfg_targets, tag="lm"):
    """cfg_targets == "auto"  -> discover from the model (recommended, portable).
    An explicit list -> used as given, but any name absent from the model is reported;
    that warning is the difference between a 25%-attached adapter and a real one."""
    found, counts = discover_lora_targets(model)
    if cfg_targets == "auto" or cfg_targets == ["auto"]:
        print("[{}] LoRA targets (auto): {}".format(tag, found), flush=True)
        print("[{}]   layers per target: {}".format(
            tag, {k: counts[k] for k in found}), flush=True)
        return found
    want = list(cfg_targets)
    missing = [w for w in want if w not in counts]
    if missing:
        print("[{}] WARNING: LoRA targets not present in this model: {}".format(tag, missing),
              flush=True)
        print("[{}]          model actually has: {}".format(tag, found), flush=True)
        print("[{}]          set LORA_TARGETS = \"auto\" unless you mean to skip them.".format(tag),
              flush=True)
    hit = [w for w in want if w in counts]
    if not hit:
        raise RuntimeError(
            "[{}] none of LORA_TARGETS={} exist in {}. Set LORA_TARGETS = \"auto\".".format(
                tag, want, found))
    # COVERAGE, not name-existence, is the number that matters. On a hybrid stack
    # q/k/v/o_proj all exist - just only on the 1-in-4 full-attention layers - so a
    # name check reports "4 of 4 requested" while the adapter reaches ~16% of the model.
    cov = sum(counts[h] for h in hit)
    tot = sum(counts.values())
    print("[{}] LoRA targets: {}  ({} of {} requested, {}/{} linear modules = {:.0%})".format(
        tag, hit, len(hit), len(want), cov, tot, cov / tot if tot else 0), flush=True)
    if tot and cov / tot < 0.5:
        print("[{}] WARNING: this adapter reaches only {:.0%} of the model's linear "
              "layers.".format(tag, cov / tot), flush=True)
        print("[{}]          Typical of a hybrid attention stack. Set LORA_TARGETS = "
              "\"auto\".".format(tag), flush=True)
    return hit


def load_base_lm(model_id, dtype, device, tag="lm"):
    """Load the base model in the requested dtype - and VERIFY that it actually is.

    transformers renamed `torch_dtype` to `dtype` in v5, but from_pretrained SWALLOWS
    unknown keyword arguments instead of raising, so passing the wrong spelling does not
    fail loudly - it quietly loads float32. A 4B model in fp32 is ~16 GiB instead of ~8,
    and with two models resident on a 24 GiB card that is the whole difference between
    running and OOM. So: try the old name first (accepted by 4.x AND still by 5.x), then
    assert the dtype we actually got.
    """
    from transformers import AutoModelForCausalLM
    import transformers
    try:
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_id, torch_dtype=dtype, trust_remote_code=True,
                low_cpu_mem_usage=True)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                model_id, dtype=dtype, trust_remote_code=True,
                low_cpu_mem_usage=True)
        got = next(model.parameters()).dtype
        if got != dtype:
            print("[{}] WARNING: asked for {} but the model loaded as {} - casting. "
                  "(a dtype kwarg was ignored by transformers {})".format(
                      tag, dtype, got, transformers.__version__), flush=True)
            model = model.to(dtype)
        model = model.to(device)
        n = sum(p.numel() for p in model.parameters())
        print("[{}] {} loaded: {:,} params in {} -> {}  (transformers {})".format(
            tag, model_id, n, next(model.parameters()).dtype, device,
            transformers.__version__), flush=True)
        return model
    except (ValueError, KeyError) as exc:
        raise RuntimeError("\n".join([
            "[{}] cannot load {!r} with transformers {}.".format(
                tag, model_id, transformers.__version__),
            "  {}".format(exc),
            "",
            "  Qwen3 (model_type 'qwen3') needs transformers >= 4.51.",
            "      pip install -U 'transformers>=4.51,<5'",
            "  PIN BELOW 5: transformers v5 is a major break against older peft/torch,",
            "  and a bare 'pip install -U transformers' will pull it.",
            "",
            "  If you meant Qwen3.5 instead: it is a HYBRID stack (model_type",
            "  'qwen3_5'), needs transformers >= 5.2, and wants causal_conv1d + fla or",
            "  its Gated-DeltaNet path silently falls back to slow, memory-hungry ops.",
            "      pip install -U 'transformers>=5.2' causal-conv1d fla",
            "  Keep LORA_TARGETS = 'auto' there: an explicit q/k/v/o list reaches only",
            "  the 1-in-4 full-attention layers.",
        ])) from exc


# ============================================================
# 2. AGENT LM
# ============================================================

class AgentLM:
    """One base, TWO LoRAs, one active at a time (use()):

        "agent"   every participant, and the decision-maker's turns before it settles
        "dm"      writes the settlement

    Adapters off (ref_mode) is the frozen base model, used only by evaluate.py's baseline arm:
    LoRA's B matrix is zero-initialised, so adapters-off is exactly the untrained model."""

    WHO = {"agent": "default", "dm": "dm"}      # role -> peft adapter name

    def __init__(self, cfg=RL_CFG, adapter_path=None, train=True, dm_path=None):
        import torch
        from transformers import AutoTokenizer
        from peft import LoraConfig, PeftModel, get_peft_model

        self.torch = torch
        self.cfg = cfg
        dev = cfg.DEVICE
        if "cuda" in str(dev) and not torch.cuda.is_available():
            print("[agent] CUDA unavailable -> cpu", flush=True)
            dev = "cpu"
        self.device = dev
        self.calls = 0

        print("[agent] loading {} -> {}".format(cfg.MODEL, dev), flush=True)
        self.tok = AutoTokenizer.from_pretrained(cfg.MODEL, trust_remote_code=True)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        # Scoring wants right padding (it never pads at all); generation wants left.
        # generate_batch flips it per call and restores it, so this is only the default.
        self.tok.padding_side = "right"
        dtype = getattr(torch, cfg.DTYPE) if dev != "cpu" else torch.float32
        base = load_base_lm(cfg.MODEL, dtype, dev, "agent")
        for p in base.parameters():
            p.requires_grad = False
        targets = resolve_lora_targets(base, cfg.LORA_TARGETS, "agent")

        lora = lambda: LoraConfig(                              # noqa: E731
            r=cfg.LORA_R, lora_alpha=cfg.LORA_ALPHA, lora_dropout=cfg.LORA_DROPOUT,
            bias="none", task_type="CAUSAL_LM", target_modules=targets)
        if bool(adapter_path) != bool(dm_path):
            raise ValueError("load both 8B adapters or neither")
        if adapter_path:
            print("[agent] adapters loaded from {} and {}".format(adapter_path, dm_path),
                  flush=True)
            self.model = PeftModel.from_pretrained(base, adapter_path, is_trainable=train)
            self.model.load_adapter(dm_path, adapter_name="dm", is_trainable=train)
        else:
            self.model = get_peft_model(base, lora())
            self.model.add_adapter("dm", lora())
        self._base_only = False
        self.model.set_adapter("default")

        if train and cfg.GRAD_CHECKPOINT and "cuda" in str(dev):
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            self.model.enable_input_require_grads()

        # See the note in opd.RouterLM: declare the training-forward behaviour instead of
        # being warned about it. generate()/generate_batch() pass use_cache=True
        # explicitly, so the rollout keeps its KV cache.
        try:
            self.model.config.use_cache = False
            if hasattr(self.model, "base_model"):
                self.model.base_model.model.config.use_cache = False
        except AttributeError:
            pass

        self.model.train() if train else self.model.eval()
        if cfg.LORA_DROPOUT:
            print("[agent] WARNING: LORA_DROPOUT={} means the scoring pass draws a "
                  "different dropout mask than generation did; the importance ratio will "
                  "not match the sampled trajectory".format(cfg.LORA_DROPOUT), flush=True)
        n_tr = {w: sum(p.numel() for p in self.params(w)) for w in self.WHO}
        if len(set(n_tr.values())) != 1 or not n_tr["dm"]:
            raise RuntimeError("the two 8B adapters differ in size: {}".format(n_tr))
        print("[agent] trainable params: {:,} per adapter (agent, dm)  (thinking={})".format(
            n_tr["dm"], cfg.ENABLE_THINKING), flush=True)

    # ---------- adapter control ----------

    @contextlib.contextmanager
    def ref_mode(self):
        """Adapters OFF = the frozen base model. use() does nothing inside."""
        self._base_only = True
        try:
            with self.model.disable_adapter():
                yield
        finally:
            self._base_only = False

    def use(self, who):
        """Make one adapter the active (and the only trainable) one."""
        if not self._base_only:
            self.model.set_adapter(self.WHO[who])

    def params(self, who):
        """This adapter's LoRA weights, whichever adapter is active now."""
        tag = ".{}.".format(self.WHO[who])
        return [p for n, p in self.model.named_parameters() if "lora_" in n and tag in n]

    # ---------- prompting ----------

    def render_prompt(self, user: str, system: str) -> str:
        """Applied ONCE. The rendered string is stored and reused verbatim in the update,
        so there is no re-templating drift between sampling and scoring."""
        msgs = [{"role": "system", "content": system},
                {"role": "user", "content": user}]
        try:
            return self.tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True,
                enable_thinking=self.cfg.ENABLE_THINKING)
        except TypeError:
            return self.tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True)

    # ---------- sampling ----------

    def generate(self, user: str, system: str, max_new_tokens: int,
                 who: str = "agent") -> Tuple[str, str]:
        torch = self.torch
        self.use(who)
        rendered = self.render_prompt(user, system)
        enc = self.tok(rendered, return_tensors="pt", truncation=True,
                       max_length=self.cfg.MAX_SEQ_LEN).to(self.device)
        self.calls += 1
        # eval() for rollout is a THROUGHPUT fix, not a semantic one: HF refuses a KV
        # cache when a train()-mode model has gradient checkpointing on, making every
        # token re-run a full forward. With LORA_DROPOUT=0.0 eval and train are
        # numerically identical, so this does not reintroduce a sampled-vs-scored mismatch.
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                out = self.model.generate(
                    **enc, max_new_tokens=max_new_tokens, do_sample=True,
                    temperature=self.cfg.TEMPERATURE, top_p=self.cfg.TOP_P,
                    top_k=self.cfg.TOP_K, use_cache=True,
                    pad_token_id=self.tok.pad_token_id)
        finally:
            self.model.train(was_training)
        text = self.tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return rendered, text

    def generate_batch(self, users, system: str, max_new_tokens: int, who: str = "agent",
                       temperature=None):
        """N prompts -> N (rendered_prompt, completion_text) pairs, in ONE forward stack.

        Decode at batch 1 is memory-bandwidth bound, so a batch costs barely more than one
        sequence.

        LEFT padding, always. A decoder-only model continues from the last position, so
        right-padding would have every short prompt generating from a run of PAD tokens.
        """
        torch = self.torch
        self.use(who)
        rendered = [self.render_prompt(u, system) for u in users]
        prev_side = self.tok.padding_side
        self.tok.padding_side = "left"
        try:
            enc = self.tok(rendered, return_tensors="pt", padding=True, truncation=True,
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
                    **enc, max_new_tokens=max_new_tokens, do_sample=True,
                    temperature=temperature or self.cfg.TEMPERATURE, top_p=self.cfg.TOP_P,
                    top_k=self.cfg.TOP_K, use_cache=True,
                    pad_token_id=self.tok.pad_token_id)
        finally:
            self.model.train(was_training)

        n_prompt = enc["input_ids"].shape[1]
        texts = [self.tok.decode(row[n_prompt:], skip_special_tokens=True)
                 for row in out]
        return list(zip(rendered, texts))

    # ---------- per-token log-probabilities ----------

    def span_token_range(self, continuation: str, span):
        """Char span -> token index range [a, b) over the tokenised continuation.

        Boundaries are resolved by tokenising the prefixes, which is exact whenever the
        span starts and ends on a token boundary and off by at most one token when a BPE
        merge straddles it. That is acceptable here: the spans are JSON string values, so
        both boundaries sit next to a quote character.
        """
        if span is None:
            return None
        s_ch, e_ch = span
        if e_ch <= s_ch:
            return None
        a = len(self.tok(continuation[:s_ch], add_special_tokens=False).input_ids)
        b = len(self.tok(continuation[:e_ch], add_special_tokens=False).input_ids)
        return (a, max(b, a + 1))

    def token_logprobs(self, rendered_prompt: str, continuation: str, span=None,
                       with_grad: bool = False, use_ref: bool = False,
                       want_entropy: bool = False):
        """Per-token log pi over the CREDIT SPAN of `continuation`.

        Returns a 1-D tensor of length n_scored (carrying grad if with_grad), or None if
        the span cannot be scored.

        span=None       -> score every generated token
        span=(a, b)     -> score only the tokens covering continuation[a:b]
        use_ref=True    -> score under the adapter-OFF reference policy
        want_entropy    -> also return per-token H(t), which ttpo.confident_error_mask
                           needs. It comes off the log-softmax we already computed, so
                           it costs one extra reduction and no extra forward pass.
                           Returns (logprobs, entropy) instead of logprobs.

        Only the span is softmaxed; it is an interior window of the generation.
        """
        torch = self.torch
        import torch.nn.functional as F

        # add_special_tokens=False: `rendered_prompt` already carries the chat template's
        # special tokens AS TEXT, so letting the tokeniser add its own would shift every
        # position by one and silently score the wrong tokens.
        p_ids = self.tok(rendered_prompt, return_tensors="pt",
                         add_special_tokens=False).input_ids
        c_ids = self.tok(continuation, return_tensors="pt",
                         add_special_tokens=False).input_ids
        n_cont = c_ids.shape[1]
        if n_cont == 0:
            return None

        rng = self.span_token_range(continuation, span) if span else (0, n_cont)
        if rng is None:
            return None
        a, b = max(0, rng[0]), min(n_cont, rng[1])
        if b <= a:
            return None

        full = torch.cat([p_ids, c_ids], dim=1).to(self.device)
        if full.shape[1] > self.cfg.MAX_SEQ_LEN:
            return None
        am = torch.ones_like(full)

        ctx = self.ref_mode() if use_ref else contextlib.nullcontext()
        grad_ctx = contextlib.nullcontext() if with_grad else torch.no_grad()
        with ctx, grad_ctx:
            try:
                out = self.model(input_ids=full, attention_mask=am,
                                 logits_to_keep=n_cont + 1)
                logits = out.logits[:, :-1, :]
            except TypeError:
                out = self.model(input_ids=full, attention_mask=am)
                logits = out.logits[:, -(n_cont + 1):-1, :]
            if logits.shape[1] != n_cont:
                logits = logits[:, -n_cont:, :]
            logits = logits[:, a:b, :]
            tgt = c_ids[:, a:b].to(self.device)

            # chunked: a [1, 400, 152k] float32 log_softmax is ~243MB, and with grad the
            # graph holds it for the whole backward.
            parts, ents = [], []
            n_score = b - a
            for i in range(0, n_score, self.cfg.LOGP_CHUNK):
                lg = logits[:, i:i + self.cfg.LOGP_CHUNK, :].float()
                lp = F.log_softmax(lg, dim=-1)
                parts.append(lp.gather(-1, tgt[:, i:i + self.cfg.LOGP_CHUNK]
                                       .unsqueeze(-1)).squeeze(-1).squeeze(0))
                if want_entropy:
                    with torch.no_grad():
                        ents.append(-(lp.exp() * lp).sum(-1).squeeze(0))
            out_lp = torch.cat(parts, dim=0)
            if want_entropy:
                return out_lp, torch.cat(ents, dim=0)
            return out_lp

    # ---------- io ----------

    def release(self):
        # device-scoped: see the note in opd.RouterLM.release
        if "cuda" in str(self.device):
            with self.torch.cuda.device(self.device):
                self.torch.cuda.empty_cache()

    def save(self, root):
        """root/agent/ and root/dm/, each a normal one-adapter folder."""
        os.makedirs(root, exist_ok=True)
        # peft writes the adapter called "default" into the folder itself and any other one
        # into a subfolder with its name, so "dm" lands in root/dm.
        self.model.save_pretrained(os.path.join(root, "agent"), selected_adapters=["default"])
        self.model.save_pretrained(root, selected_adapters=["dm"])
        self.tok.save_pretrained(os.path.join(root, "agent"))


# ============================================================
# REWARD
# ============================================================

def frac(results):
    return sum(1 for v in results.values() if v) / len(results) if results else 0.0


def official_success(content, prov):
    """`success`: 1 iff the settlement was graded and EVERY check passes. No training guard."""
    return int(bool(content or prov) and all(content.values()) and all(prov.values()))


def dm_reward(content, prov, n_decoys, field_of):
    """R_DM of one settlement (config.REWARD) and its parts. `content` must be graded on the
    first MAX_COMMITMENTS commitments; field_of[check] is the decision field a content check
    reads, None for a commitment check. An unreadable settlement has no results and scores 0."""
    R = config.REWARD
    if not content and not prov:
        return 0.0, {k: 0.0 for k in ("success", "decision", "commitment", "provenance",
                                      "complete", "decoys")}
    q = frac({**{("c", k): v for k, v in content.items()},
              **{("p", k): v for k, v in prov.items()}})
    parts = {"success": R.SUCCESS * official_success(content, prov),
             "decision": R.DECISION * frac({k: v for k, v in content.items() if field_of[k]}),
             "commitment": R.COMMITMENT * frac(
                 {k: v for k, v in content.items() if not field_of[k]}),
             "provenance": R.PROVENANCE * frac(prov),
             "complete": R.COMPLETE * q ** R.COMPLETE_POW,
             "decoys": -R.DECOY * n_decoys}
    return float(sum(parts.values())), parts


def group_reward(dm_rewards, turns):
    """R_group: the mean R_DM of the record's settlements, less the cost of the turns used."""
    return sum(dm_rewards) / len(dm_rewards) + config.REWARD.TURN * turns


def reward_bounds() -> Tuple[float, float]:
    """(no settlement at the turn cap, everything right on turn 2)."""
    R = config.REWARD
    return R.TURN * config.ENV.TURN_CAP_FIXED, (
        R.SUCCESS + R.DECISION + R.COMMITMENT + R.PROVENANCE + R.COMPLETE + 2 * R.TURN)


# ============================================================
# GROUP ADVANTAGES
# ============================================================

def degenerate(rewards, eps=1e-9):
    """Every rollout in the group scored the same: the group teaches nothing."""
    if len(rewards) < 2:
        return True
    return (max(rewards) - min(rewards)) <= eps


def group_std(rewards):
    g = len(rewards)
    if g < 2:
        return 0.0
    vals = [float(r) for r in rewards]
    mean = sum(vals) / g
    return (sum((v - mean) ** 2 for v in vals) / (g - 1)) ** 0.5


def grpo_advantages(rewards, clip=None, eps=None):
    """A_i = (r_i - mean_j r_j) / (std_j r_j + ADV_EPS), sample std. A degenerate group
    returns zeros, not 0/eps."""
    g = len(rewards)
    if g < 2 or degenerate(rewards):
        return [0.0] * g
    eps = GRPO_CFG.ADV_EPS if eps is None else eps
    vals = [float(r) for r in rewards]
    mean = sum(vals) / g
    std = group_std(vals)
    out = [(v - mean) / (std + eps) for v in vals]
    if clip:
        out = [max(-clip, min(clip, a)) for a in out]
    return out


def rloo_advantages(rewards, clip=None):
    """A_i = r_i - mean_{j != i} r_j. No std division."""
    g = len(rewards)
    if g < 2:
        return [0.0] * g
    tot = float(sum(rewards))
    out = [(float(r) - (tot - float(r)) / (g - 1)) for r in rewards]
    if clip:
        out = [max(-clip, min(clip, a)) for a in out]
    return out


def group_advantages(rewards, clip=None, estimator=None):
    est = (estimator or GRPO_CFG.ESTIMATOR).lower()
    if est == "grpo":
        return grpo_advantages(rewards, clip=clip)
    if est == "rloo":
        return rloo_advantages(rewards, clip=clip)
    raise ValueError("unknown ESTIMATOR {!r} (want 'grpo' or 'rloo')".format(est))


def agent_group_advantages(group, clip=None):
    """E2. Per-participant advantages for one scenario's group of rollouts.

    `group` is the list of run_batch results for one scenario; each carries agent_rewards
    {agent_id: R_i}. Returns {agent_id: ([advantage per rollout], group mean of R_i)}: each
    agent's own R_i normalised across the rollouts, so an agent is credited only for its own
    disclosure cost on top of the shared R_train."""
    out = {}
    for aid in sorted({a for g in group for a in g["agent_rewards"]}):
        rs = [g["agent_rewards"][aid] for g in group]
        out[aid] = (group_advantages(rs, clip=clip), sum(rs) / len(rs))
    return out


def reinforce_loss(logp, advantage, mask=None):
    """-A * mean_t log pi(y_t) over one span; the caller sums across spans.

    MEAN over tokens, so a 400-token settlement and a 20-token line are one decision each.
    `mask` is TTPO's confident-error mask, for negative-advantage spans only; the mean is
    then over the surviving tokens."""
    if mask is None:
        return -(float(advantage) * logp.mean())
    denom = mask.sum().clamp(min=1.0)
    return -(float(advantage) * (logp * mask).sum() / denom)
