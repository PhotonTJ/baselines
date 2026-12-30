"""One interface to the language model, three ways to get one.

    make_llm("Qwen/Qwen3-8B")         a local Hugging Face model (hub id or folder path)
    make_llm("api:<model name>")      any OpenAI-compatible server (vLLM, OpenRouter, ...)
    make_llm("mock")                  a scripted stand-in, for smoke tests only

`is_local(llm)` says whether the model runs in this process. It then
batches the requests of meetings played in parallel threads; see localmodel.py.

Every model answers `chat(messages, max_tokens, temperature, top_p, top_k, n)` with a list
of `n` reply strings.

The API backend reads its address and key from the environment and nowhere else:
    LLM_API_BASE   e.g. http://localhost:8000/v1
    LLM_API_KEY    the key, if the server wants one
"""
import os
import re
import threading
import time

import localmodel


def _strip_thinking(text):
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


class HFChat:
    """A local chat model through transformers. Thinking is switched off for models whose
    chat template supports the switch (Qwen3); anything left in <think> tags is removed."""

    def __init__(self, path, dtype="bfloat16", device_map="one", weights=False, **vllm):
        """vLLM generates where it can be used (localmodel.py); self.model is then None.
        weights=True: this step needs the weights in this process, so transformers it is.
        vllm: lora_rank and reserve, for localmodel.start_vllm."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.name = path
        self.tok = localmodel.load(AutoTokenizer, path)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        # Set by strategist.py when a LoRA strategist is attached to THESE weights (one
        # copy of the model in memory serves both roles): a function returning a context
        # in which the adapter is switched off, so the dialogue model stays the frozen
        # base model.
        self.without_adapter = None
        self.lock = threading.Lock()        # held while the model runs
        self.model = None
        self.engine = None if weights else localmodel.start_vllm(path, dtype, **vllm)
        if self.engine is None:
            self.model = localmodel.load(
                AutoModelForCausalLM, path, torch_dtype=getattr(torch, dtype),
                device_map=localmodel.placement(device_map))
            self.model.eval()
            self.engine = localmodel.Engine(torch, self.tok.pad_token_id, self.lock)
        self.stop_ids = localmodel.stop_ids(
            self.tok, localmodel.find(path) if self.model is None else self.model)

    def _prompt(self, messages):
        try:
            return self.tok.apply_chat_template(messages, tokenize=False,
                                                add_generation_prompt=True,
                                                enable_thinking=False)
        except TypeError:
            return self.tok.apply_chat_template(messages, tokenize=False,
                                                add_generation_prompt=True)

    def chat(self, messages, max_tokens=128, temperature=0.8, top_p=0.95, top_k=20, n=1):
        ids = self.tok(self._prompt(messages),
                       add_special_tokens=False)["input_ids"]   # the template has them
        rows = localmodel.rows_for(ids, n, max_tokens, temperature, top_p, top_k, self.stop_ids)
        out = self.engine.submit(rows, self.model, "base", self.without_adapter)
        replies = [_strip_thinking(self.tok.decode(o, skip_special_tokens=True)) for o in out]
        return replies * n if len(replies) == 1 and n > 1 else replies


class APIChat:
    """An OpenAI-compatible /chat/completions endpoint."""

    def __init__(self, model):
        import requests
        self.requests = requests
        self.name = model
        self.base = os.environ.get("LLM_API_BASE", "").rstrip("/")
        if not self.base:
            raise SystemExit("set LLM_API_BASE (e.g. http://localhost:8000/v1) to use "
                             "--llm api:<model>")
        self.key = os.environ.get("LLM_API_KEY", "")

    def chat(self, messages, max_tokens=128, temperature=0.8, top_p=0.95, top_k=20, n=1):
        body = {"model": self.name, "messages": messages, "max_tokens": max_tokens,
                "temperature": temperature, "top_p": top_p, "n": n}
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        last = None
        for attempt in range(6):
            try:
                r = self.requests.post(self.base + "/chat/completions", json=body,
                                       headers=headers, timeout=300)
                if r.status_code == 200:
                    got = [_strip_thinking(c["message"].get("content") or "")
                           for c in r.json()["choices"]]
                    if len(got) < n and got:        # a server that ignores `n`
                        got += self.chat(messages, max_tokens, temperature, top_p,
                                         top_k, n - len(got))
                    return got
                last = "HTTP %s: %s" % (r.status_code, r.text[:300])
                if r.status_code in (400, 401, 403, 404):
                    break
            except Exception as e:                      # network hiccup: retry
                last = repr(e)
            time.sleep(min(60, 2 ** attempt))
        raise RuntimeError("LLM API call failed: %s" % last)


def make_llm(spec, dtype="bfloat16", device_map="one", **local):
    if spec == "mock":
        from mock_llm import MockChat
        return MockChat()
    if spec.startswith("api:"):
        return APIChat(spec[4:])
    return HFChat(spec, dtype=dtype, device_map=device_map, **local)


def is_local(llm):
    return isinstance(llm, HFChat)
