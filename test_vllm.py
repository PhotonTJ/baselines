"""Checks of vLLM behind the baselines (localmodel.VLLMEngine).

    python test_vllm.py                         no GPU, no vLLM needed: a stand-in for the vllm
                                                package runs a tiny random model on the CPU.
                                                Every baseline must write, through vLLM, exactly
                                                what it writes through transformers (greedy):
                                                plain model, LoRA adapters, DAT's prefix
    python test_vllm.py --model Qwen/Qwen3-8B   the real vLLM and model on this GPU: speed, prompts
                                                given as embeddings (DAT), a LoRA adapter
"""
import argparse
import concurrent.futures
import importlib.machinery
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
PARTS = {"common": HERE, "epo": "epo", "tom": "sotopia_tom", "omega": "sotopia_omega",
         "rl": "sotopia_rl", "dat": "dat"}
COUNT = [0, 0]
CHATML = (
    "{% for m in messages %}<|im_start|>{{ m.role }}{{ '\\n' }}{{ m.content }}<|im_end|>"
    "{{ '\\n' }}{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant{{ '\\n' }}"
    "{% endif %}")
ASK = [{"role": "user", "content": "Who has the budget for the new clinic?"}]
GREEDY = dict(max_tokens=12, temperature=0.0)


def check(what, ok, detail=""):
    COUNT[0 if ok else 1] += 1
    print("%s  %s%s" % ("ok  " if ok else "FAIL", what, "" if ok else "  " + str(detail)),
          flush=True)


# ------------------------------------------------------------------ a stand-in for vllm
def fake_vllm(started):
    """The part of vLLM's interface that localmodel.py uses, with vLLM's own names, so an
    unknown argument is an error here too. Every step() adds one token to every request."""
    import torch
    from transformers import AutoModelForCausalLM

    class SamplingParams:
        def __init__(self, n=1, temperature=1.0, top_p=1.0, top_k=0, seed=None,
                     stop_token_ids=None, max_tokens=16, detokenize=True):
            assert 0 < top_p <= 1 and top_k >= -1 and n == 1
            self.__dict__.update(temperature=temperature, top_p=top_p, top_k=top_k, seed=seed,
                                 stop=set(stop_token_ids or ()), max_tokens=max_tokens)

    class LoRARequest:
        def __init__(self, lora_name, lora_int_id, lora_path):
            assert lora_int_id >= 1 and os.path.exists(
                os.path.join(lora_path, "adapter_config.json"))
            self.lora_int_id, self.lora_path = lora_int_id, lora_path

    class Engine:
        def __init__(self, model, rank, embeds):
            self.base, self.rank, self.embeds = model, rank, embeds
            self.open, self.loras, self.most = {}, {}, 0

        def add_request(self, request_id, prompt, params, arrival_time=None,
                        lora_request=None):
            assert isinstance(request_id, str) and request_id not in self.open
            if "prompt_embeds" in prompt:
                assert self.embeds and prompt["prompt_embeds"].dim() == 2
                x = prompt["prompt_embeds"].float()
            else:
                x = self.base.get_input_embeddings()(torch.tensor(prompt["prompt_token_ids"]))
            if lora_request is not None:
                with open(os.path.join(lora_request.lora_path, "adapter_config.json")) as f:
                    assert json.load(f)["r"] <= self.rank
            g = torch.Generator().manual_seed(params.seed) if params.seed is not None else None
            self.open[request_id] = [x.detach(), params, lora_request, [], g]

        def _model(self, lora):
            """A copy with the adapter merged in."""
            if lora is None:
                return self.base
            if lora.lora_int_id not in self.loras:
                import copy
                from peft import PeftModel
                self.loras[lora.lora_int_id] = PeftModel.from_pretrained(
                    copy.deepcopy(self.base), lora.lora_path).merge_and_unload().eval()
            return self.loras[lora.lora_int_id]

        def step(self):
            out = []
            self.most = max(self.most, len(self.open))
            for rid, r in list(self.open.items()):
                x, p, lora, said, g = r
                with torch.no_grad():
                    logits = self._model(lora)(inputs_embeds=x[None]).logits[0, -1].float()
                    token = int(logits.argmax()) if not p.temperature else int(
                        torch.multinomial(torch.softmax(logits / p.temperature, -1), 1,
                                          generator=g))
                    r[0] = torch.cat([x, self.base.get_input_embeddings()(
                        torch.tensor([token])).float()])
                said.append(token)
                end = token in p.stop or len(said) >= p.max_tokens
                if end:
                    del self.open[rid]
                out.append(types.SimpleNamespace(
                    request_id=rid, finished=end,
                    outputs=[types.SimpleNamespace(token_ids=tuple(said))]))
            return out

    class LLM:
        def __init__(self, model, *, dtype="auto", seed=0, gpu_memory_utilization=0.9,
                     max_model_len=None, enable_lora=False, max_loras=1, max_lora_rank=16,
                     enable_prompt_embeds=False, language_model_only=False):
            assert os.path.isdir(model) and 0 < gpu_memory_utilization <= 1
            assert max_lora_rank in (1, 8, 16, 32, 64, 128, 256, 320, 512)
            started.append(dict(share=gpu_memory_utilization, lora=enable_lora,
                                embeds=enable_prompt_embeds, max_len=max_model_len))
            net = AutoModelForCausalLM.from_pretrained(model, dtype=torch.float32).eval()
            self.llm_engine = Engine(net, max_lora_rank if enable_lora else 0,
                                     enable_prompt_embeds)

    mod, lora, req = (types.ModuleType(n) for n in ("vllm", "vllm.lora", "vllm.lora.request"))
    mod.__spec__ = importlib.machinery.ModuleSpec("vllm", None)
    mod.LLM, mod.SamplingParams, mod.__version__ = LLM, SamplingParams, "stand-in"
    req.LoRARequest = LoRARequest
    sys.modules.update({"vllm": mod, "vllm.lora": lora, "vllm.lora.request": req})


def tiny_folder(path):
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
    vocab = {c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>",
                                   pad_token="<|endoftext|>",
                                   additional_special_tokens=["<|im_start|>"])
    fast.chat_template = CHATML
    torch.manual_seed(0)
    Qwen3ForCausalLM(Qwen3Config(
        vocab_size=len(fast), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=8192,
        eos_token_id=fast.eos_token_id, pad_token_id=fast.pad_token_id)).save_pretrained(path)
    fast.save_pretrained(path)


def shake(torch, model, name=""):
    """Give fresh adapters weights that change what the model says."""
    torch.manual_seed(5 + len(name))
    for n, p in model.named_parameters():
        if "lora_B" in n and name in n:
            p.data = torch.randn_like(p) * 0.3


# ------------------------------------------------------------------ one baseline
def part(name, folder, tmp):
    """Runs in its own process, inside the baseline's folder."""
    import torch
    started = []
    fake_vllm(started)
    if name == "common":
        from common import llm, localmodel
    else:
        import llm
        import localmodel
    localmodel._gpu_memory = lambda: (78.0, 80.0)
    localmodel.LOG = lambda *a: None
    os.environ.pop("LLM_ENGINE", None)
    kw = dict(dtype="float32", device_map=None)
    args = argparse.Namespace(
        llm=folder, llm_dtype="float32", llm_device_map=None, lora_r=8, lora_alpha=16,
        lora_dropout=0.0, cutoff_len=4096, strategist=folder, strategist_dtype="float32",
        strategist_device_map=None, strategy_temperature=0.0, strategy_max_tokens=12,
        tuning="lora")
    say = lambda model, **k: model.chat(ASK, **dict(GREEDY, **k))[0]

    if name in ("common", "tom"):
        ours, theirs = llm.make_llm(folder, weights=True, **kw), llm.make_llm(folder, **kw)
        check("%s: vLLM runs the model and no weights are loaded beside it" % name,
              theirs.model is None and theirs.engine.label == "vLLM stand-in"
              and ours.model is not None and len(started) == 1)
        check("%s: the same greedy reply as transformers" % name, say(ours) == say(theirs),
              (say(ours), say(theirs)))
        check("%s: the same stop tokens" % name, ours.stop_ids == theirs.stop_ids)
    if name == "tom":
        import random
        import config
        import data
        import evaluate
        from mock_llm import MockChat
        said = []
        log = types.SimpleNamespace(log=said.append)
        plain = config.defaults()
        check("tom: 128 meetings at once with vLLM, one at a time through transformers",
              [config.workers(plain, log, m, m) for m in (theirs, ours)] == [128, 1])

        class Scripted:
            """The scripted model behind an engine: slow by chance, seeded per call."""
            engine = types.SimpleNamespace(workers=128)

            def chat(self, messages, **k):
                time.sleep(random.random() / 200)
                return MockChat(seed=localmodel.next_seed()).chat(messages, **k)

        def meetings(arm, n):
            plain.workers, records = n, []
            store = types.SimpleNamespace(keys=set, add=records.append, records=records)
            model = Scripted()
            evaluate.play(log, store, data.load("valid")[:24], model, model, plain, arm)
            return json.dumps(records, sort_keys=True, default=str)
        same = [arm for arm in ("none", "tom_coach", "tom_belief")
                if meetings(arm, 1) == meetings(arm, 0)]
        check("tom: 24 meetings at once are the same meetings as one at a time, state and "
              "coach calls included", len(same) == 3 and "128 meetings at a time" in said, same)
    if name == "common":
        def many(n_workers):
            got = []
            localmodel.run_jobs(
                list(range(24)), lambda i: theirs.chat(
                    [{"role": "user", "content": "Item %d" % i}], max_tokens=6 + i % 5,
                    temperature=0.9, top_p=1.0, top_k=0, n=2), n_workers,
                lambda i, r: got.append(r), localmodel.seed_thread)
            return got
        one, all_ = many(1), many(16)
        check("16 meetings at once get the replies they get one at a time, and share batches",
              one == all_ and theirs.engine.engine.most > 8, theirs.engine.engine.most)
        check("two samples of one prompt differ", any(a != b for a, b in one))
        check("--workers: 128 with vLLM, 32 with transformers, 1 without a local model",
              [localmodel.workers(0, m) for m in (theirs, ours, None)] == [128, 32, 1]
              and localmodel.workers(7, theirs) == 7)

        def fails(call):
            try:
                call()
            except RuntimeError as e:
                return str(e)
        too_long = fails(lambda: theirs.chat([{"role": "user", "content": "a" * 9000}]))
        check("a prompt that does not fit is an error, not a shorter reply",
              "VLLM_MAX_LEN" in (too_long or "") and say(theirs) == say(ours), too_long)
        real, theirs.engine.engine.step = theirs.engine.engine.step, lambda: 1 / 0
        check("if vLLM dies, the meetings stop instead of waiting forever",
              "ZeroDivision" in (fails(lambda: say(theirs)) or "")
              and "vLLM stopped" in (fails(lambda: say(theirs)) or ""))
        said = []
        localmodel.LOG = said.append
        results = []
        for free, engine in ((78, ""), (4, ""), (78, "transformers")):
            localmodel._gpu_memory = lambda: (float(free), 5.0 if free < 5 else 80.0)
            os.environ["LLM_ENGINE"] = engine
            results.append(llm.make_llm(folder, **kw).model is None)
        check("too little memory, or LLM_ENGINE=transformers: transformers generates, and the "
              "log says why", results == [True, False, False] and len(said) == 3
              and "GB" in said[1], (results, said))
        check("results.json will name what generated",
              set(localmodel.GENERATED_BY) == {"vLLM stand-in", "transformers"})

    if name == "omega":
        import student
        s, paths = student.Student(folder, args), []
        for i in range(2):
            shake(torch, s.model, "x" * i if i == 0 else "")
            for n, p in s.model.named_parameters():
                if "lora_B" in n:
                    p.data = p.data * (1 + 2 * i)
            paths.append(os.path.join(tmp, "c%d" % i))
            s.save(paths[-1])
        served = student.load(paths[0], args)
        check("omega: a trained student speaks through vLLM", type(served).__name__
              == "ServedStudent" and started[-1]["lora"])
        first = student.Student(folder, args, checkpoint=paths[0])
        check("omega: the same greedy replies: student, untrained participants",
              say(served) == say(first) and say(served.base_view()) == say(first.base_view())
              and say(first) != say(first.base_view()), (say(served), say(first)))
        served.switch(paths[1])
        first.switch(paths[1])
        check("omega: after switching to the next checkpoint too", say(served) == say(first))
        check("omega: 128 meetings at once",
              localmodel.workers(0, served, served.base_view()) == 128)

    if name == "rl":
        import student
        s, paths = student.make(folder, args), {}
        for a in ("bc", "grpo_epoch1"):
            s.new(a, {"r": 8, "alpha": 16, "dropout": 0.0})
            shake(torch, s.model, a)
            paths[a] = os.path.join(tmp, a)
            s.save(a, paths[a])
        served = student.make(folder, args, lora_rank=8)
        for a in paths:
            served.load(a, paths[a], trainable=False)
        check("rl: training keeps the weights, the later steps speak through vLLM",
              type(s).__name__ == "Student" and type(served).__name__ == "ServedStudent"
              and len(started) == 1)
        mine = [say(s.view(a)) for a in paths] + [say(s.base_view())]
        its = [say(served.view(a)) for a in paths] + [say(served.base_view())]
        check("rl: the same greedy replies: two policies and the untrained model",
              mine == its and len(set(mine)) == 3, (mine, its))
        policy = student.load_policy(paths["bc"], args)
        check("rl: step 4's policy", say(policy.view("policy")) == mine[0])
        check("rl: 128 meetings at once", localmodel.workers(0, served.view("bc")) == 128)

    if name == "epo":
        import strategist
        dialogue = llm.make_llm(folder, weights=True, **kw)
        s = strategist.trainable(folder, args, dialogue)
        shake(torch, s.model)
        path = os.path.join(tmp, "strategist")
        s.save(path)
        served_llm = llm.make_llm(folder, **dict(kw, **strategist.engine_for(path, args)))
        served = strategist.load(path, args, served_llm)
        check("epo: the trained strategist and the dialogue model share one vLLM",
              type(served).__name__ == "ServedStrategist" and len(started) == 1
              and served.engine is served_llm.engine)
        check("epo: the same greedy strategy and the same dialogue reply",
              served.propose(ASK) == s.propose(ASK) and say(served_llm) == say(dialogue)
              and served.propose(ASK) != say(dialogue), (served.propose(ASK), s.propose(ASK)))
        args.strategist = "Qwen/other"
        check("epo: with two different models vLLM is left out",
              strategist.engine_for(None, args) == {"weights": True})

    if name == "dat":
        import steering
        with_vllm = steering.make(folder, args)
        os.environ["LLM_ENGINE"] = "transformers"
        plain = steering.make(folder, args)
        ids = plain.codec.prompt_ids(ASK)
        prefix = plain.embedding_matrix()[[40, 90]] * 3
        check("dat: vLLM for the replies, the weights for the states",
              with_vllm.vllm is not None and plain.vllm is None and started[-1]["embeds"]
              and torch.allclose(with_vllm.state(ids), plain.state(ids)))
        both = [[x.generate(ids, z, 12, 0.0) for z in (None, prefix)]
                for x in (with_vllm, plain)]
        check("dat: the same greedy replies without and with a prefix",
              both[0] == both[1] and both[0][0] != both[0][1], both)
        check("dat: vLLM's share is bounded and 64 meetings are played at once",
              started[-1]["share"] < 0.4 and localmodel.workers(0, with_vllm) == 64)
        os.environ.pop("LLM_ENGINE")
        localmodel._gpu_memory = lambda: (15.0, 40.0)
        check("dat: on a card without room for both, transformers does everything",
              steering.make(folder, args).vllm is None)


# ------------------------------------------------------------------ the real thing
def real(spec):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from common import llm as llm_mod, localmodel
    path = localmodel.find(spec)
    os.environ["LLM_ENGINE"] = "vllm"
    t = time.time()
    eng = localmodel.start_vllm(spec, lora_rank=8, beside=True, reserve=3.0)
    print("started in %.0f s" % (time.time() - t))
    tok = localmodel.load(__import__("transformers").AutoTokenizer, spec)
    stop = localmodel.stop_ids(tok, path)
    with open(os.path.join(path, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)

    def ids_of(text):
        return tok(tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False),
                   add_special_tokens=False)["input_ids"]

    def greedy(ids, adapter=None, prefix=None):
        row = localmodel.Row(ids, 40, 0.0, 1.0, 0, stop, 0, prefix=prefix)
        return eng.submit([row], adapter)[0]
    ids = ids_of("Name three things a hospital committee has to agree on.")
    plain = greedy(ids)
    print("a reply: %r" % tok.decode(plain, skip_special_tokens=True))
    check("a reply comes back", len(plain) > 3)

    for f in sorted(os.listdir(path)):
        if f.endswith(".safetensors"):
            with safe_open(os.path.join(path, f), "pt") as st:
                key = next((k for k in st.keys() if k.endswith("embed_tokens.weight")), None)
                if key:
                    table = st.get_tensor(key)
                    break
    eng.embed = lambda ids, prefix: table[ids]
    check("the same prompt as embeddings starts the same reply (DAT's way in)",
          greedy(ids, prefix=table[:0])[:8] == plain[:8])

    d, hidden = tempfile.mkdtemp(), cfg["hidden_size"]
    out = cfg["num_attention_heads"] * cfg.get("head_dim", hidden // cfg["num_attention_heads"])
    try:
        replies = []
        for scale in (0.0, 1.0):
            sub = os.path.join(d, "scale%g" % scale)
            os.makedirs(sub)
            torch.manual_seed(0)
            weights = {}
            for layer in range(cfg["num_hidden_layers"]):
                stem = "base_model.model.model.layers.%d.self_attn.q_proj.lora_" % layer
                weights[stem + "A.weight"] = torch.randn(8, hidden)
                weights[stem + "B.weight"] = torch.randn(out, 8) * scale
            save_file(weights, os.path.join(sub, "adapter_model.safetensors"))
            with open(os.path.join(sub, "adapter_config.json"), "w") as f:
                json.dump({"peft_type": "LORA", "task_type": "CAUSAL_LM", "r": 8,
                           "lora_alpha": 16, "lora_dropout": 0.0, "bias": "none",
                           "target_modules": ["q_proj"], "base_model_name_or_path": path}, f)
            replies.append(greedy(ids, sub))
        check("an adapter of zeros changes nothing and a random one does",
              replies[0][:8] == plain[:8] and replies[1] != plain)
    finally:
        shutil.rmtree(d, ignore_errors=True)

    filler = "The committee reviewed the proposal and noted several open questions. "
    asks = [ids_of(filler * (40 + 10 * (i % 5)) + "\nSummarise point %d briefly." % i)
            for i in range(256)]
    for n_workers, n in ((1, 6), (32, 96), (128, 256)):
        tokens = []
        t = time.time()
        localmodel.run_jobs(
            asks[:n], lambda x: eng.submit(localmodel.rows_for(x, 1, 160, 0.8, 0.95, 20, stop)),
            n_workers, lambda x, r: tokens.append(len(r[0])), localmodel.seed_thread)
        took = time.time() - t
        print("%3d at a time: %5.2f s per reply, %5.0f tokens a second"
              % (n_workers, took / n, sum(tokens) / took))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="", help="test the real vLLM with this model")
    ap.add_argument("--part", default="", help=argparse.SUPPRESS)
    ap.add_argument("--folder", default="", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.part:
        sys.path.insert(0, os.getcwd())
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            part(args.part, args.folder, tmp)
        print("COUNT %d %d" % tuple(COUNT))
        return
    if args.model:
        real(args.model)
    else:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            tiny_folder(folder)

            def run(name):
                return subprocess.run(
                    [sys.executable, os.path.abspath(__file__), "--part", name, "--folder",
                     folder], cwd=os.path.join(HERE, PARTS[name]), text=True, encoding="utf-8",
                    errors="replace", capture_output=True)
            for name, out in zip(PARTS, concurrent.futures.ThreadPoolExecutor(3).map(
                    run, PARTS)):
                lines = out.stdout.splitlines()
                print("\n".join(x for x in lines if x.startswith(("ok ", "FAIL"))))
                last = lines[-1].split() if lines else [""]
                if out.returncode or last[0] != "COUNT":
                    check("%s ran to its end" % name, False, out.stderr[-1500:])
                    continue
                COUNT[0] += int(last[1])
                COUNT[1] += int(last[2])
    print("\n%d checks passed, %d failed" % tuple(COUNT))
    raise SystemExit(1 if COUNT[1] else 0)


if __name__ == "__main__":
    main()
