"""The frozen language model, and how a prefix gets in front of a prompt.

    state(ids)                    the planner's input: the last layer's hidden state at the
                                  LAST token of the plain prompt (paper section 4; code:
                                  hidden_states[-1][:, -1, :]). Always read WITHOUT a prefix.
    generate(ids, prefix, ...)    the model's reply with the prefix embeddings in front of
                                  the prompt's token embeddings (after the beginning-of-text
                                  token, if the prompt starts with one: the authors' code;
                                  Qwen prompts have none). prefix None: the plain model.
    clone_nll(ids, target, prefix)  the negative log-likelihood of an utterance the plain
                                  model produced, with the prefix in place (paper Eq. 5).

No parameter of the model ever gets a gradient (requires_grad is False on all of them); in
clone_nll the gradient only passes THROUGH the model to reach the prefix.

Three of them, with the same methods:
    Steerer       a Hugging Face chat model (Qwen3-8B), or `tiny`: a 2-layer random model
                  with bytes as tokens, for testing this code on a CPU
    MockSteerer   --llm mock: the scripted model writes the text; the state is a fixed
                  random vector per prompt, and a prefix that points in one hidden
                  direction makes the scripted chair ask for specifics (which makes the
                  scripted advisors reveal more). The planner and the RL code that run on
                  top of it are the real ones, so `--llm mock` needs PyTorch too. Its
                  numbers mean nothing.
"""
import hashlib
import math
import re
import threading

import llm as llm_mod
import localmodel

SETTLE_MARK = "Record the final decision now"       # in prompts.chair_settle and only there


def is_settlement(messages):
    return SETTLE_MARK in messages[-1]["content"]


# ------------------------------------------------------------------ text <-> tokens
class HFCodec:
    def __init__(self, hf):
        self.hf, self.tok = hf, hf.tok
        self.end_id = self._end_of_turn()
        self.stop_ids = {i for i in (self.end_id, self.tok.eos_token_id) if i is not None}
        self.pad_id = self.tok.pad_token_id
        self.bos_id = self.tok.bos_token_id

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

    def text_ids(self, text):
        return list(self.tok(text, add_special_tokens=False)["input_ids"])

    def decode(self, ids):
        return llm_mod._strip_thinking(self.tok.decode(ids, skip_special_tokens=True))


class ByteCodec:
    """For --llm tiny: bytes as tokens, a trivial chat format. Tests only."""
    pad_id, bos_id, end_id, vocab = 256, 257, 258, 259
    stop_ids = {258}
    keep = 1500                     # bytes of prompt kept, so a CPU run stays fast

    def prompt_ids(self, messages):
        text = "".join("<%s>\n%s\n" % (m["role"], m["content"]) for m in messages)
        return [self.bos_id] + list((text + "<assistant>\n").encode("utf-8"))[-self.keep:]

    def text_ids(self, text):
        return list(text.encode("utf-8"))

    def decode(self, ids):
        return bytes(i for i in ids if i < 256).decode("utf-8", "replace")


def _tiny_model(torch):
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


# ------------------------------------------------------------------ the real thing
class Steerer:
    local = True

    def __init__(self, base, args):
        import torch
        self.torch, self.name = torch, base
        if base == "tiny":
            self.codec, self.model, self.lock = ByteCodec(), _tiny_model(torch), threading.Lock()
        else:
            hf = llm_mod.HFChat(base, args.llm_dtype, args.llm_device_map, weights=True)
            self.codec, self.model, self.lock = HFCodec(hf), hf.model, hf.lock
        self.engine = localmodel.Engine(torch, self.codec.pad_id, self.lock)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()
        self.embed = self.model.get_input_embeddings()
        self.d_model = self.d_state = int(self.model.config.hidden_size)
        self.state_calls = 0
        # the replies come from vLLM if a second copy of the model fits on the GPU; the 8 GB
        # are for reading states and for the self-clone's backward pass
        self.vllm = None if base == "tiny" else localmodel.start_vllm(
            base, args.llm_dtype, reserve=8.0, beside=True)
        if self.vllm is not None:
            self.vllm.embed = self._embeddings
            self.engine.QUIET = 0.005           # it only reads states now: do not wait long

    def _embeddings(self, ids, prefix):
        with self.torch.no_grad():
            return self._with_prefix(ids, prefix)[0].cpu()

    @property
    def device(self):
        return self.embed.weight.device

    def embedding_matrix(self):
        return self.embed.weight.detach().float()

    def _prefix_at(self, ids):
        """After the beginning-of-text token, if the prompt starts with one."""
        return 1 if self.codec.bos_id is not None and ids and ids[0] == self.codec.bos_id else 0

    def _with_prefix(self, ids, prefix):
        """Input embeddings: the prompt's, with the prefix in front."""
        torch = self.torch
        e = self.embed(torch.tensor([ids], device=self.device))
        if prefix is None:
            return e
        z = prefix.to(device=e.device, dtype=e.dtype).unsqueeze(0)
        at = self._prefix_at(ids)
        return torch.cat([e[:, :at], z, e[:, at:]], dim=1)

    # ---- the state ----
    def state(self, ids):
        """-> float32 CPU vector. Requests of several threads share a forward pass."""
        self.state_calls += 1
        row = localmodel.Row(ids, 0, 0, 1.0, 0, (), 0)
        return self.engine.submit([row], self.model, "state")[0]

    # ---- speaking ----
    def replies(self, ids, prefix, max_tokens, temperature, top_p=1.0, top_k=0, n=1):
        """-> n replies (one if greedy). Requests of several threads share a batch, each
        with its own prefix or none."""
        rows = localmodel.rows_for(ids, n, max_tokens, temperature, top_p, top_k,
                                   self.codec.stop_ids, prefix=prefix,
                                   prefix_at=self._prefix_at(ids))
        out = self.engine.submit(rows, self.model) if self.vllm is None \
            else self.vllm.submit(rows)
        return [self.codec.decode(o[:-1] if o and o[-1] in self.codec.stop_ids else o)
                for o in out]

    def generate(self, ids, prefix, max_tokens, temperature, top_p=1.0, top_k=0):
        return self.replies(ids, prefix, max_tokens, temperature, top_p, top_k)[0]

    def chat(self, messages, max_tokens=128, temperature=0.8, top_p=0.95, top_k=20, n=1):
        got = self.replies(self.codec.prompt_ids(messages), None, max_tokens, temperature,
                           top_p, top_k, n)
        return got * n if len(got) == 1 and n > 1 else got

    def speak(self, messages, ids, prefix, max_tokens, temperature, top_p, top_k):
        return self.generate(ids, prefix, max_tokens, temperature, top_p, top_k)

    # ---- stage 1 ----
    def target_ids(self, text, max_tokens):
        """The utterance's tokens, with the end-of-turn token unless the utterance was cut
        by the token limit (the model did not choose to stop there)."""
        ids = self.codec.text_ids(text)
        return ids if len(ids) >= max_tokens else ids + [self.codec.end_id]

    def clone_nll(self, ids, target, prefix):
        """Mean negative log-likelihood per target token (a tensor that carries a
        gradient to the prefix)."""
        torch = self.torch
        e = torch.cat([self._with_prefix(ids, prefix),
                       self.embed(torch.tensor([target], device=self.device))], dim=1)
        logits = self.model(inputs_embeds=e, use_cache=False,
                            logits_to_keep=len(target) + 1).logits[0, :-1].float()
        return torch.nn.functional.cross_entropy(
            logits, torch.tensor(target, device=logits.device))

    def clone_mode(self, on, grad_checkpointing=True):
        """Gradient checkpointing for the stage-1 backward passes: the model has no dropout,
        so switching it to train mode changes nothing else."""
        if on and grad_checkpointing:
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            self.model.train()
        else:
            if grad_checkpointing:
                self.model.gradient_checkpointing_disable()
            self.model.eval()


# ------------------------------------------------------------------ the scripted one
class MockSteerer:
    local = True
    name = "mock"
    d_state = d_model = 32
    THRESHOLD = 0.3

    def __init__(self, args=None):
        import torch
        from mock_llm import MockChat
        self.torch, self.mock = torch, MockChat(seed=None)
        self.device = torch.device("cpu")
        self.state_calls = 0
        g = torch.Generator().manual_seed(7)
        self._emb = torch.randn(200, self.d_model, generator=g) \
            * torch.linspace(2.0, 0.2, self.d_model)
        self.codec = self

    # the codec half
    def prompt_ids(self, messages):
        return hashlib.sha256("\n".join(m["content"] for m in messages).encode()).digest()

    def target_ids(self, text, max_tokens):
        return text.split() or ["(nothing)"]

    def embedding_matrix(self):
        return self._emb

    def state(self, ids):
        self.state_calls += 1
        g = self.torch.Generator().manual_seed(int.from_bytes(ids[:6], "big"))
        return self.torch.randn(self.d_state, generator=g) * 3 + 1

    def lean(self, prefix):
        """How far a prefix points in the direction that makes the chair ask better."""
        return float(prefix[0, 0])

    def chat(self, messages, **kw):
        return self.mock.chat(messages, **kw)

    def speak(self, messages, ids, prefix, max_tokens, temperature, top_p, top_k):
        import mock_llm
        text = self.mock.chat(messages, max_tokens=max_tokens, temperature=temperature)[0]
        if prefix is not None and self.lean(prefix) > self.THRESHOLD \
                and "Reply with what you say" in messages[-1]["content"]:
            return "%s from each of you." % mock_llm.ASK
        return text

    def clone_nll(self, ids, target, prefix):
        base = 0.5 + 0.1 * math.tanh(len(target) / 50)
        return (prefix ** 2).mean() + base if prefix is not None else self.torch.tensor(base)

    def clone_mode(self, on, grad_checkpointing=True):
        pass


def make(spec, args):
    if spec == "mock":
        return MockSteerer(args)
    if spec.startswith("api:"):
        raise SystemExit("DAT reads the model's hidden state and feeds it embeddings: a "
                         "served model cannot do that. Give --llm a Hugging Face id or a "
                         "local folder")
    return Steerer(spec, args)


# ------------------------------------------------------------------ the steered voice
class SteeredVoice:
    """What the meeting calls instead of the model when a steered participant speaks:
    state -> planner -> (+ noise) -> prefix -> the frozen model's reply. Every call leaves
    one entry in `trace`, in order."""

    def __init__(self, steerer, planner, which, noise=None, speaker=None):
        self.steerer, self.planner, self.which = steerer, planner, which
        self.noise, self.speaker, self.trace = noise, speaker, []

    def chat(self, messages, max_tokens=128, temperature=0.8, top_p=0.95, top_k=20, n=1):
        settle = is_settlement(messages)
        ids = self.steerer.codec.prompt_ids(messages)
        if settle and not self.planner.meta["steer_settlement"]:
            self.trace.append({"speaker": self.speaker, "steered": False})
            return [self.steerer.speak(messages, ids, None, max_tokens, temperature,
                                       top_p, top_k)]
        state = self.steerer.state(ids)
        clone, action = self.planner.act(state, self.which)
        if self.noise is not None:
            action = action + self.noise(action.shape[0])
        reply = self.steerer.speak(messages, ids, self.planner.prefix(action), max_tokens,
                                   temperature, top_p, top_k)
        self.trace.append({"speaker": self.speaker, "steered": True, "state": state,
                           "clone": clone, "action": action})
        return [reply]


# ------------------------------------------------------------------ reading the actions
def _cos(a, b):
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if na and nb else 0.0


def summary(records):
    """The steering itself, read off the records (None when nobody was steered).

    action_norm                how long the action is
    shift_from_clone           how far the action is from the self-cloned one (0 for the
                               self-clone row; noise included for the buffer)
    cosine_within_meeting      consecutive actions of one participant in one meeting
    cosine_between_meetings    the first actions of different meetings. Near 1 = the planner
                               emits the same prefix whatever it reads
    """
    norms, shifts, within, first = [], [], [], []
    for r in records:
        last = {}
        for t in r["transcript"]:
            d = t.get("dat")
            if not d or not d.get("steered"):
                continue
            norms.append(d["action_norm"])
            shifts.append(d["shift_from_clone"])
            if t["speaker"] in last:
                within.append(_cos(last[t["speaker"]], d["action"]))
            elif not last:
                first.append(d["action"])
            last[t["speaker"]] = d["action"]
    if not norms:
        return None
    pairs = [_cos(first[i], first[i + 1]) for i in range(len(first) - 1)]

    def mean(xs):
        return round(sum(xs) / len(xs), 4) if xs else None

    return {"steered_actions": len(norms), "action_norm": mean(norms),
            "shift_from_clone": mean(shifts), "cosine_within_meeting": mean(within),
            "cosine_between_meetings": mean(pairs)}
