"""One interface to the language model, three ways to get one.

    make_llm("Qwen/Qwen3-8B")         a local Hugging Face model (hub id or folder path)
    make_llm("api:<model name>")      any OpenAI-compatible server (OpenRouter, vLLM, ...)
    make_llm("mock")                  a scripted stand-in, for smoke tests only

Every model answers `chat(messages, max_tokens, temperature, top_p, top_k, n)` with a list
of `n` reply strings. `is_local(llm)` says whether the model runs in this process. It then
batches the requests of meetings played in parallel threads; see localmodel.py.

WHERE AN API MODEL'S ADDRESS AND KEY COME FROM. Never from a source file or a command line.
Each role has its own pair of environment variables, so the expert can be a hosted model
while everything else is local:

    role "EXPERT" (step 1, --expert_llm):  EXPERT_API_BASE, EXPERT_API_KEY
    role "LLM"    (everything else):       LLM_API_BASE,    LLM_API_KEY

    EXPERT_API_BASE defaults to https://openrouter.ai/api/v1 (the default expert is an
    OpenRouter model id). When the address is openrouter.ai and EXPERT_API_KEY is not set,
    OPENROUTER_API_KEY is used.

A file called `.env` in this folder (git-ignored; KEY=VALUE lines) is read too; the real
environment wins over it.

GUARD. A key is only ever sent to the address it was given for. In particular the value of
OPENAI_API_KEY is refused for any host other than api.openai.com.
"""
import os
import re
import threading
import time
import urllib.parse

import localmodel

HERE = os.path.dirname(os.path.abspath(__file__))
OPENROUTER = "https://openrouter.ai/api/v1"


def _strip_thinking(text):
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def read_env_file(path=None):
    """KEY=VALUE lines of the folder's .env, for keys the environment does not have."""
    path = path or os.path.join(HERE, ".env")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.replace("export ", "").strip()
            os.environ.setdefault(key, value.strip().strip("'\""))


class HFChat:
    """A local chat model through transformers. Thinking is switched off for models whose
    chat template supports the switch (Qwen3); anything left in <think> tags is removed.

    `adapter` is set by student.py when LoRA adapters are attached to THESE weights: one
    copy of the model in memory then serves the student (adapters on) and the untrained
    participants (adapters off, through `BaseView`). With vLLM it is the adapter's folder."""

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
        self.adapter = None                 # the PeftModel wrapping self.model, if any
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

    def render(self, messages):
        try:
            return self.tok.apply_chat_template(messages, tokenize=False,
                                                add_generation_prompt=True,
                                                enable_thinking=False)
        except TypeError:
            return self.tok.apply_chat_template(messages, tokenize=False,
                                                add_generation_prompt=True)

    def chat(self, messages, max_tokens=128, temperature=0.8, top_p=0.95, top_k=20, n=1,
             use_adapter=True):
        ids = self.tok(self.render(messages),
                       add_special_tokens=False)["input_ids"]   # the template has them
        rows = localmodel.rows_for(ids, n, max_tokens, temperature, top_p, top_k, self.stop_ids)
        if self.adapter is None:
            out = self.engine.submit(rows, self.model)
        elif use_adapter:
            out = self.engine.submit(rows, self.adapter, "adapter")
        elif self.model is None:            # vLLM, the plain model
            out = self.engine.submit(rows)
        else:
            out = self.engine.submit(rows, self.adapter, "base", self.adapter.disable_adapter)
        replies = [_strip_thinking(self.tok.decode(o, skip_special_tokens=True)) for o in out]
        return replies * n if len(replies) == 1 and n > 1 else replies


class BaseView:
    """The same local model with its adapters switched off: the untrained participants of
    a meeting in which only the chair is the student."""

    def __init__(self, hf):
        self.hf = hf
        self.name = hf.name + " (adapters off)"

    def chat(self, messages, **kw):
        return self.hf.chat(messages, use_adapter=False, **kw)


class APIChat:
    """An OpenAI-compatible /chat/completions endpoint."""

    def __init__(self, model, role="LLM"):
        import requests
        read_env_file()
        self.requests = requests
        self.name = model
        default = OPENROUTER if role == "EXPERT" else ""
        self.base = os.environ.get(role + "_API_BASE", default).rstrip("/")
        if not self.base:
            raise SystemExit("set %s_API_BASE (e.g. http://localhost:8000/v1) to use "
                             "'api:%s'" % (role, model))
        self.host = urllib.parse.urlparse(self.base).hostname or ""
        self.key = os.environ.get(role + "_API_KEY", "")
        if not self.key and self.host.endswith("openrouter.ai"):
            self.key = os.environ.get("OPENROUTER_API_KEY", "")
        openai_key = os.environ.get("OPENAI_API_KEY", "")
        if self.key and openai_key and self.key == openai_key \
                and self.host != "api.openai.com":
            raise SystemExit("refusing to send the OpenAI key to %s: it is only sent to "
                             "api.openai.com. Set %s_API_KEY to that server's own key."
                             % (self.host, role))
        self.role = role
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self._count = threading.Lock()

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
                    reply = r.json()
                    usage = reply.get("usage") or {}
                    with self._count:
                        self.calls += 1
                        self.prompt_tokens += usage.get("prompt_tokens") or 0
                        self.completion_tokens += usage.get("completion_tokens") or 0
                    got = [_strip_thinking(c["message"].get("content") or "")
                           for c in reply.get("choices") or []]
                    if not got:
                        last = "the server returned no choices: %s" % str(reply)[:300]
                    else:
                        if len(got) < n:            # a server that ignores `n`
                            got += self.chat(messages, max_tokens, temperature, top_p,
                                             top_k, n - len(got))
                        return got
                else:
                    last = "HTTP %s: %s" % (r.status_code, r.text[:300])
                    if r.status_code in (400, 401, 402, 403, 404):
                        break
            except Exception as e:                      # network hiccup: retry
                last = repr(e)
            time.sleep(min(60, 2 ** attempt))
        raise RuntimeError("LLM API call failed (%s): %s" % (self.host, last))

    def usage(self):
        return {"model": self.name, "host": self.host, "calls": self.calls,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens}


def make_llm(spec, dtype="bfloat16", device_map="one", role="LLM", **local):
    if spec == "mock":
        from mock_llm import MockChat
        return MockChat(seed=None)
    if spec.startswith("api:"):
        return APIChat(spec[4:], role)
    return HFChat(spec, dtype=dtype, device_map=device_map, **local)


def is_local(llm):
    """True when the model runs in this process."""
    return isinstance(llm, (HFChat, BaseView)) or getattr(llm, "local", False)
