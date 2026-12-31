"""gemma.py - everything that differs from E6 because the models are Gemma 3, in one place.
From ICLR's train_1100_big_gemma. That folder never produced a result, and its Gemma-4B/Qwen-8B
sibling loaded the checkpoint whole, so load_text_lm first runs for real in param/gpu_check.py.

1. GATED. google/gemma-3-* needs HF_TOKEN from an account that accepted the licence on both
   model cards. Only param/setup.sh downloads; the GPU node reads the cache offline.
2. MULTIMODAL. The 4B and 12B checkpoints wrap a vision tower around the text model.
   load_text_lm keeps the text decoder and lm_head as a Gemma3ForCausalLM and refuses to
   return if any tensor was left unloaded.
3. A REPLY ENDS WITH <end_of_turn>, not <eos>. setup_tokenizer makes it the tokenizer's eos,
   and generation stops on both.
4. ONE <bos>. The rendered template already contains it, so every call that tokenises a
   rendered prompt passes add_special_tokens=False. check_template asserts it at startup.
5. SLIDING-WINDOW CACHE. 5 of 6 layers look back 1024 tokens only. load_text_lm clears the
   repo's cache_implementation ("hybrid": static and compiled for every new shape), so
   generate() uses the dynamic cache, which keeps just the window on those layers.

Gemma 3 has no thinking mode.
"""

from __future__ import annotations

import copy
import os

TOKEN = os.environ.get("HF_TOKEN", "")   # gated repo: export HF_TOKEN, or `huggingface-cli login`

END_OF_TURN = "<end_of_turn>"


def _export():
    tok = (TOKEN or "").strip()
    if tok:
        for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
            os.environ.setdefault(var, tok)


def token():
    """The token to hand to from_pretrained, or None."""
    return (os.environ.get("HF_TOKEN") or TOKEN or "").strip() or None


_export()


# ============================================================
# TOKENIZER / TEMPLATE
# ============================================================

def render_chat(tok, msgs):
    """The ONE place a prompt gets templated, for both models. Gemma 3's template folds
    the system message into the first user turn itself."""
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def setup_tokenizer(tok, tag="lm"):
    """<end_of_turn> as eos; <pad> is already defined on Gemma."""
    eot = tok.convert_tokens_to_ids(END_OF_TURN)
    if eot is None or eot == tok.unk_token_id:
        raise RuntimeError("[{}] tokenizer has no {} token - not a Gemma 3 -it "
                           "tokenizer?".format(tag, END_OF_TURN))
    tok.eos_token = END_OF_TURN
    if tok.pad_token is None:
        tok.pad_token = "<pad>"
    print("[{}] eos -> {!r} (id {}), pad {!r} (id {})".format(
        tag, tok.eos_token, tok.eos_token_id, tok.pad_token, tok.pad_token_id), flush=True)
    check_template(tok, tag)
    return tok


def check_template(tok, tag="lm"):
    """Exactly one BOS, at position 0, when a rendered prompt is tokenized the way every
    call site in this folder does it (add_special_tokens=False)."""
    text = render_chat(tok, [{"role": "system", "content": "S"},
                             {"role": "user", "content": "U"}])
    ids = tok(text, add_special_tokens=False).input_ids
    n_bos = sum(1 for i in ids if i == tok.bos_token_id)
    if n_bos != 1 or ids[0] != tok.bos_token_id:
        raise RuntimeError("[{}] expected exactly one <bos> at position 0, got {} "
                           "(first ids {})".format(tag, n_bos, ids[:5]))
    if "S" not in text or "<start_of_turn>model" not in text:
        raise RuntimeError("[{}] unexpected chat template output: {!r}".format(tag, text))
    print("[{}] template ok: one <bos>, system folded into the user turn".format(tag),
          flush=True)


def stop_ids(tok):
    """Token ids that end a reply: <end_of_turn> and <eos>."""
    out = [tok.convert_tokens_to_ids(END_OF_TURN)]
    raw_eos = tok.convert_tokens_to_ids("<eos>")
    if raw_eos is not None and raw_eos not in out:
        out.append(raw_eos)
    return out


# ============================================================
# MODEL
# ============================================================

def load_text_lm(model_id, dtype, device, tag="lm"):
    """Load a Gemma 3 checkpoint and return ONLY its text model as a Gemma3ForCausalLM,
    on `device`, in `dtype`. See the module docstring, points 2 and 5."""
    import torch
    import transformers
    from transformers import AutoConfig, GenerationConfig

    kw = dict(low_cpu_mem_usage=True, token=token())
    cfg = AutoConfig.from_pretrained(model_id, token=token())

    if getattr(cfg, "text_config", None) is None:     # a text-only Gemma 3 (e.g. 1B)
        from transformers import AutoModelForCausalLM
        try:
            lm = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, **kw)
        except TypeError:
            lm = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, **kw)
        lm = lm.to(device)
    else:
        from transformers import Gemma3ForCausalLM, Gemma3ForConditionalGeneration
        kw["device_map"] = {"": str(device)}
        try:
            mm = Gemma3ForConditionalGeneration.from_pretrained(
                model_id, torch_dtype=dtype, **kw)
        except TypeError:
            mm = Gemma3ForConditionalGeneration.from_pretrained(model_id, dtype=dtype, **kw)

        inner = getattr(mm, "language_model", None)
        if inner is not None and hasattr(inner, "lm_head"):          # transformers <= 4.52
            body, head = inner.model, inner.lm_head
        else:                                                        # transformers >= 4.53
            body, head = mm.model.language_model, mm.lm_head

        with torch.device("meta"):
            lm = Gemma3ForCausalLM(copy.deepcopy(body.config))
        lm.model = body
        lm.lm_head = head
        lm.config = body.config                  # one config object, shared with the layers
        lm.generation_config = copy.deepcopy(mm.generation_config)
        # adapter_config.json and peft's vocabulary check read these
        lm.name_or_path = lm.config._name_or_path = model_id
        del mm, inner

        left = [n for n, t in list(lm.named_parameters()) + list(lm.named_buffers())
                if t.device.type == "meta"]
        if left:
            raise RuntimeError("[{}] text-model extraction left {} tensors on the meta "
                               "device (e.g. {}) - transformers {} changed the Gemma 3 "
                               "layout.".format(tag, len(left), left[:3],
                                                transformers.__version__))
        tied = lm.lm_head.weight.data_ptr() == lm.model.embed_tokens.weight.data_ptr()
        print("[{}] vision tower dropped; lm_head tied to embeddings: {}".format(tag, tied),
              flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    got = next(lm.parameters()).dtype
    if got != dtype:
        print("[{}] WARNING: loaded as {} not {} - casting".format(tag, got, dtype),
              flush=True)
        lm = lm.to(dtype)

    # stop on <end_of_turn> as well as <eos>, whatever the repo's generation_config says
    gc = lm.generation_config or GenerationConfig()
    eos = gc.eos_token_id
    eos = list(eos) if isinstance(eos, (list, tuple)) else ([eos] if eos is not None else [])
    for t in (1, 106):                       # <eos>, <end_of_turn> in the Gemma 3 vocab
        if t not in eos:
            eos.append(t)
    gc.eos_token_id = eos
    gc.cache_implementation = None
    lm.generation_config = gc
    return lm
