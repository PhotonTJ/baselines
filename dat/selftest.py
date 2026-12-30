"""Checks the data, the meeting rules and everything DAT adds, with scripted and tiny models.

    python selftest.py

A few minutes, no GPU, no model download, no network. Run it once after copying the folder
and after any change to the code. It must end with "N of N checks passed".

The checks of the planner, the RL and the steering need PyTorch (the last group also
transformers). Where those are missing they are SKIPPED with a note and a pass says nothing
about that code.

The last check compares this folder with the shared `common/` package the other baselines
use (split, scores, every participant's prompt, a scripted meeting turn for turn). It is
skipped, with a note, when `common/` is not next to this folder.
"""
import argparse
import collections
import importlib.util
import os
import random
import shutil
import sys
import tempfile

import config
import data
import episode
import meeting
import oracle
import planner as planner_mod
import prompts
import runlog
import step1_selfclone
import step2_rl
import step3_validate
import steering
import td3bc
import verifier
from mock_llm import ASK, MockChat

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print("%s  %s%s" % ("PASS" if ok else "FAIL", name, ("  - " + detail) if detail else ""),
          flush=True)


class Recorder:
    """Passes calls on to a model and keeps what was sent and answered."""

    def __init__(self, inner):
        self.inner, self.calls = inner, []

    def chat(self, messages, **kw):
        out = self.inner.chat(messages, **kw)
        self.calls.append({"messages": messages, "reply": out[0]})
        return out


class PlainPlanner:
    """Only what episode.play needs, when the actions do not matter."""

    def __init__(self, steer="chair", settlement=True):
        self.meta = {"steer": steer, "steer_settlement": settlement}


def rl_args(**kw):
    args = config.defaults()
    for k, v in kw.items():
        setattr(args, k, v)
    return args


# ================================================================ without PyTorch
def environment(rows, train, ids):
    args = config.defaults()
    mcfg = config.meeting_config(args)
    check("1100 scenarios, 100 per domain",
          len(rows) == 1100 and set(collections.Counter(
              s["domain"] for s in rows).values()) == {100})
    sizes = {k: len(v) for k, v in ids.items()}
    check("split is train 720 / valid 45 / test_seen 135 / test_unseen 200", sizes == {
        "train": 720, "valid": 45, "test_seen": 135, "test_unseen": 200}, str(sizes))
    sha = runlog._file_sha(data.SPLIT_FILE)
    check("data/split.json is the split the other baselines use (sha256)",
          sha == data.SPLIT_SHA256, "found %s" % sha)

    want = dict(llm="Qwen/Qwen3-8B", seed=1, steer="chair", plain_settlement=False,
                upmap="pca", action_dim=64, n_prefix=2, planner_hidden=4096,
                corpus_episodes=1, clone_lr=1e-3, clone_epochs=10, clone_batch=16,
                val_size=0.1, buffer_episodes=2880, explore_sigma=0.25,
                collect_temperature=0.0, reward="pass_rate", alpha=2.5, gamma=0.99, tau=0.005,
                policy_noise=0.2, noise_clip=0.5, policy_freq=2, batch_size=1024,
                critic_lr=1e-5, actor_lr=1e-6, rl_steps=750, chair_temperature=-1.0,
                temperature=0.8, top_p=0.95, top_k=20)
    wrong = {k: (getattr(args, k), v) for k, v in want.items() if getattr(args, k) != v}
    check("the defaults are the chosen ones: the alternative column for D6 (2,880 episodes), "
          "D7 (PCA) and D9 (best on valid), the plan's default for the rest",
          not wrong, str(wrong))

    bad, n_chair, held = [], 0, 0
    for i, s in enumerate(train):
        rec = Recorder(MockChat(seed=i + 1))
        r, _ = episode.play(s, rec, mcfg)
        if len(rec.calls) != len(r["transcript"]):
            bad.append("%s: calls" % s["uid"])
            continue
        sent = {t["t"]: c for t, c in zip(r["transcript"], rec.calls)}
        for who, settle in (("chair", True), ("all", True), ("chair", False)):
            got = episode.own_utterances(s, r, who, settle)
            exp = [t["t"] for t in r["transcript"]
                   if (who == "all" or t["is_chair"]) and (settle or t["kind"] == "say")]
            if [e["t"] for e in got] != exp:
                bad.append("%s: turns of %s" % (s["uid"], who))
            if any(sent[e["t"]]["messages"] != e["messages"]
                   or sent[e["t"]]["reply"] != e["reply"] for e in got):
                bad.append("%s: prompt or reply of %s" % (s["uid"], who))
        n_chair += sum(t["is_chair"] for t in r["transcript"])
        marks = [steering.is_settlement(c["messages"]) == (t["kind"] != "say")
                 for t, c in zip(r["transcript"], rec.calls)]
        held += not all(marks)
    check("what stage 1 clones is exactly what the meeting sent and the model replied, for "
          "the chair, for everyone, and without settlements (720 train scenarios, %d chair "
          "actions)" % n_chair, not bad and n_chair >= 1858, "; ".join(bad[:3]))
    check("a settlement prompt is recognised as one, and nothing else is", held == 0)

    ex = [{"uid": s["uid"]} for s in train for _ in range(3)]
    a, b = step1_selfclone.split(ex, 0.1, 1)
    check("the held-out set is whole scenarios (72 of 720)",
          not ({e["uid"] for e in a} & {e["uid"] for e in b})
          and len({e["uid"] for e in b}) == 72 and len(a) + len(b) == len(ex))
    cps = [{"name": "a", "step": 1}, {"name": "b", "step": 2}, {"name": "c", "step": 3}]
    check("the checkpoint with the best valid pass rate is chosen, the earlier on a tie",
          step3_validate.choose(cps, {"a": .1, "b": .4, "c": .4}) == "b"
          and step3_validate.choose(cps, {"a": .1, "b": .4, "c": .5}) == "c")
    g = td3bc.returns([0, 0, 1, 0, .5], [1, 2, -1, 4, -1], 0.9)
    v1 = td3bc.variance_split([0, 0, 1, 1], ["a", "a", "b", "b"])
    v0 = td3bc.variance_split([0, 1, 0, 1], ["a", "a", "b", "b"])
    check("returns are discounted along an episode and stop at its end; the variance between "
          "scenarios is 1 when only the scenario matters and 0 when it does not",
          all(abs(x - y) < 1e-9 for x, y in zip(g, [.81, .9, 1, .45, .5]))
          and v1 == 1.0 and v0 == 0.0)


def rewards(train):
    bad, n_steps, retried = [], 0, 0
    for i, s in enumerate(train):
        r, _ = episode.play(s, MockChat(seed=i + 1), config.meeting_config(config.defaults()))
        chair = [t for t in r["transcript"] if t["is_chair"]]
        trace = [{"speaker": t["speaker"], "steered": True, "t": t["t"]} for t in chair]
        for kind in episode.REWARDS:
            st = episode.transitions(r, trace, kind)
            if [e["next"] for e in st] != list(range(1, len(st))) + [None]:
                bad.append("%s: order" % s["uid"])
            total = r["summary"]["checks_frac"]
            if kind == "shaped":
                total += r["summary"]["required_revealed"] / max(
                    1, r["summary"]["required_reveals"])
            elif any(e["r"] for e in st[:-1]):
                bad.append("%s: an early step was rewarded" % s["uid"])
            if abs(sum(e["r"] for e in st) - total) > 1e-9:
                bad.append("%s: %s rewards sum to %.3f, not %.3f" % (
                    s["uid"], kind, sum(e["r"] for e in st), total))
        n_steps += len(chair)
        retried += sum(t["kind"] == "settle_failed" for t in chair)
        plain = [dict(e, steered=t["kind"] == "say") for e, t in zip(trace, chair)]
        st = episode.transitions(r, plain)
        if len(st) != sum(t["kind"] == "say" for t in chair) or \
                st[-1]["r"] != r["summary"]["checks_frac"]:
            bad.append("%s: with a plain settlement" % s["uid"])
    check("rewards on 720 scripted meetings (%d chair steps, %d unreadable settlements): the "
          "last step gets the pass rate and the others 0; shaped adds each needed fact once, "
          "to the step it followed; with an unsteered settlement the last spoken turn gets "
          "the pass rate" % (n_steps, retried), not bad and retried > 0, "; ".join(bad[:3]))


# ================================================================ with PyTorch
def small_planner(torch, upmap="pca", d=32, a=8, hidden=24, **kw):
    meta = {"llm": "mock", "d_state": d, "d_model": d, "action_dim": a, "n_prefix": 2,
            "hidden": hidden, "upmap": upmap, "max_delta": 1.0, "steer": "chair",
            "steer_settlement": True}
    meta.update(kw)
    st = steering.MockSteerer()
    comps = planner_mod.principal_components(st.embedding_matrix(), a)[0] \
        if upmap == "pca" else None
    torch.manual_seed(3)
    p = planner_mod.Planner(meta, comps)
    p.set_stats(torch.randn(50, d) * 3 + 1)
    return p, st


def planner_checks(torch):
    import numpy as np
    g = torch.Generator().manual_seed(0)
    x = torch.randn(500, 20, generator=g) * torch.linspace(3, .1, 20) + 5
    comps, share = planner_mod.principal_components(x, 6)
    c = x.numpy().astype(np.float64)
    c = c - c.mean(0)
    _, sv, vt = np.linalg.svd(c, full_matrices=False)
    same = np.abs(np.abs(comps.numpy() @ vt[:6].T) - np.eye(6)).max()
    eye = np.abs(comps.numpy() @ comps.numpy().T - np.eye(6)).max()
    check("W: the principal components of the centred embeddings, unit length, largest first "
          "(against numpy's SVD)", same < 1e-3 and eye < 1e-5
          and abs(share - (sv[:6] ** 2).sum() / (sv ** 2).sum()) < 1e-5)

    ok = []
    for up in ("pca", "selfclone"):
        p, _ = small_planner(torch, up)
        s = torch.randn(32, generator=g) * 3
        clone, act = p.act(s, "rl")
        pre = p.prefix(act)
        ok.append(torch.equal(clone, act) and pre.shape == (2, 32))
        if up == "pca":
            ok.append(torch.equal(pre[0], pre[1])
                      and abs(float(pre[0].norm() - act.norm())) < 1e-5
                      and len(p.stage1_parameters()) == len(list(p.clone.parameters())))
        with torch.no_grad():
            p.head[-1].bias += 100.0
        d = p.act(s, "rl")[1] - clone
        ok.append(bool((d <= 1.0 + 1e-6).all()) and float(d.min()) > 0.99
                  and torch.equal(p.act(s, "clone")[1], clone))
        tmp = tempfile.mkdtemp()
        try:
            p.save(tmp, {"fitted_by": "x"})
            q = planner_mod.load(tmp)
            ok.append(torch.equal(q.act(s, "rl")[1], p.act(s, "rl")[1])
                      and torch.equal(q.prefix(act), p.prefix(act)))
        finally:
            shutil.rmtree(tmp)
        p.reset_head(1)
        ok.append(torch.equal(p.act(s, "rl")[1], clone))
    check("planner: RL starts exactly at the clone; a PCA prefix is one vector repeated, as "
          "long as the action, and W is not trained; the RL moves a dimension by at most "
          "--max_delta; saving and loading changes nothing", all(ok), str(ok))


def steering_checks(torch, train):
    p, st = small_planner(torch)
    mcfg = config.meeting_config(config.defaults())
    bad, changed, steered = [], 0, 0
    sent = []
    st.mock.chat_, states = st.mock.chat, []

    def chat(messages, **kw):
        sent.append((messages, kw.get("temperature")))
        return st.mock.chat_(messages, **kw)

    st.mock.chat = chat
    real_state = st.state
    st.state = lambda ids: states.append(ids) or real_state(ids)
    asked = {"plain": 0, "prefix": 0}
    for i, s in enumerate(train[:120]):
        sent.clear(), states.clear()
        runlog.set_seed(i)
        r, trace = episode.play(s, st, mcfg, planner=p, which="clone", temperature=0.0,
                                noise=lambda n: torch.randn(n) * .5)
        mine = episode.own_utterances(s, r)
        if states != [st.prompt_ids(e["messages"]) for e in mine]:
            bad.append("%s: the state was not read from the plain prompt" % s["uid"])
        if len(sent) != r["summary"]["llm_calls"]:
            # the scripted steered chair answers through the same mock: one call per turn
            bad.append("%s: %d calls for %d turns" % (s["uid"], len(sent), len(r["transcript"])))
        every = {e["t"]: e for e in episode.own_utterances(s, r, "all")}
        for (messages, temp), t in zip(sent, r["transcript"]):
            if messages != every[t["t"]]["messages"]:
                bad.append("%s t%d: prompt" % (s["uid"], t["t"]))
            if temp != (0.0 if t["is_chair"] else 0.8):
                bad.append("%s t%d: temperature %s" % (s["uid"], t["t"], temp))
            if ("dat" in t) != t["is_chair"]:
                bad.append("%s t%d: who is steered" % (s["uid"], t["t"]))
        for e, t in zip(trace, [t for t in r["transcript"] if t["is_chair"]]):
            steered += 1
            lean = st.lean(p.prefix(e["action"])) > st.THRESHOLD
            if t["kind"] == "say":
                asked["prefix" if lean else "plain"] += (ASK in t["text"]) == lean
                changed += lean
    st.mock.chat = st.mock.chat_
    st.state = real_state
    check("steered meetings (120): the state is read from the plain prompt, only the chair "
          "has an action, the others' prompts and sampling are the plain ones, and the prefix "
          "the planner makes is the one the model gets (%d steered turns)" % steered,
          not bad and 0 < changed and min(asked.values()) > 0, "; ".join(bad[:3]))

    p.meta["steer_settlement"] = False
    r, trace = episode.play(train[0], st, mcfg, planner=p)
    last = [t for t in r["transcript"] if t["is_chair"]][-1]
    ok = last["dat"] == {"steered": False} and \
        all(e["steered"] == (e is not trace[-1]) for e in trace)
    p.meta.update(steer_settlement=True, steer="all")
    r, trace = episode.play(train[0], st, mcfg, planner=p)
    check("--plain_settlement leaves the settlement unsteered; --steer all steers every turn",
          ok and all("dat" in t for t in r["transcript"])
          and len(trace) == len(r["transcript"]))


def rl_checks(torch):
    import numpy as np
    p, _ = small_planner(torch)
    rng = np.random.default_rng(0)
    parts, uids = [], []
    for ep in range(4000):
        st = (rng.normal(size=(2, 32)) * 3 + 1).astype(np.float32)
        with torch.no_grad():
            cl = p.clone_action(torch.tensor(st)).numpy()
        noise = (rng.normal(size=(2, 8)) * .25).astype(np.float32)
        steps = [{"speaker": "c", "t": j + 1, "state": torch.tensor(st[j]),
                  "clone": torch.tensor(cl[j]), "action": torch.tensor(cl[j] + noise[j]),
                  "next": 1 if j == 0 else None,
                  # what pays: pushing dimension 0 up, in either step, paid at the end
                  "r": 0.0 if j == 0 else float(.5 + .5 * noise[:, 0].sum())}
                 for j in range(2)]
        parts.append(step2_rl.columns(steps))
        uids.append("s%d" % (ep // 4))
    buf = step2_rl.join(parts, uids)
    ok = len(buf["reward"]) == 8000 and list(buf["next"][:4]) == [1, -1, 3, -1] \
        and list(buf["order"][:4]) == [0, 1, 0, 1] and buf["episode"][-1] == 3999
    sub = td3bc.subset(buf, range(4000, 8000))
    ok2 = list(sub["next"][:4]) == [1, -1, 3, -1] and \
        np.array_equal(sub["state"], buf["state"][4000:])
    check("the buffer keeps each step's successor inside its own meeting, also in a subset",
          ok and ok2)

    ret = td3bc.returns(buf["reward"], buf["next"], .99)
    before = {k: v.clone() for k, v in p.clone.state_dict().items()}
    args = rl_args(critic_lr=3e-4, actor_lr=3e-4, seed=1)
    agent = td3bc.TD3BC(p, td3bc.subset(buf, range(0, 7200)), args)
    for _ in range(300):
        last = agent.step()
    ev = agent.evaluate(td3bc.subset(buf, range(7200, 8000)), ret[7200:])
    with torch.no_grad():
        d = p.delta(torch.tensor(buf["state"])).mean(0)
    others = float(d[1:].abs().max())
    frozen = all(torch.equal(v, before[k]) for k, v in p.clone.state_dict().items())
    check("TD3+BC on a toy buffer that pays for one action dimension moves that dimension up "
          "and the others less, leaves the clone alone, and its critic ranks unseen actions "
          "within a scenario", float(d[0]) > .05 and float(d[0]) > 2 * others and frozen
          and ev["correlation_within_scenario"] > .3,
          "moved %.3f, others at most %.3f, correlation %.2f" % (
              float(d[0]), others, ev["correlation_within_scenario"]))

    p.reset_head(1)
    pure = td3bc.TD3BC(p, buf, rl_args(alpha=0.0, batch_size=64))
    a, b = pure.step(), pure.step()
    # the target by hand: terminal rows give the reward itself
    term = td3bc.subset(buf, [i for i in range(8000) if buf["next"][i] < 0])
    t = td3bc.TD3BC(p, dict(term), rl_args(batch_size=20000, gamma=.5))
    x = t.step()
    check("actor and target networks move every --policy_freq steps; alpha 0 is TD3 without "
          "the BC term; a last step's target is its reward",
          "actor_loss" not in a and "actor_loss" in b
          and abs(b["actor_loss"] + b["q_of_policy"]) < 1e-5
          and abs(x["target_mean"] - float(term["reward"].mean())) < .02 and last["lam"] > 0)


def tiny_checks(torch, train):
    args = argparse.Namespace(llm_dtype="float32", llm_device_map="cpu")
    st = steering.Steerer("tiny", args)
    ids = st.codec.prompt_ids(prompts.chair_turn(train[0], {}, []))[-300:]
    ids[0] = 65                                                # no BOS: the prefix goes first
    target = st.target_ids("Anna, what does the audit say?", 96)
    cut = st.target_ids("abc", 3)
    with torch.no_grad():
        out = st.model(input_ids=torch.tensor([ids + target]), output_hidden_states=True)
        lp = torch.log_softmax(out.logits[0, len(ids) - 1:-1], -1)
        hand = -lp[range(len(target)), target].mean()
        mine = st.clone_nll(ids, target, None)
        state = st.model(input_ids=torch.tensor([ids]),
                         output_hidden_states=True).hidden_states[-1][0, -1]
    check("tiny model: the clone loss is the mean NLL of the utterance's tokens (with the "
          "end-of-turn token unless it was cut), and the state is the last layer at the last "
          "prompt token", abs(float(hand - mine)) < 1e-4
          and torch.allclose(st.state(ids), state, atol=1e-4)
          and target[-1] == st.codec.end_id and cut == [97, 98, 99])

    p, _ = small_planner(torch, d=64, llm="tiny")
    p.components = planner_mod.principal_components(st.embedding_matrix(), 8)[0]
    st.clone_mode(True, True)
    s = st.state(ids)
    st.clone_mode(True, True)
    loss = st.clone_nll(ids, target, p.prefix(p.clone_action(s)))
    loss.backward()
    st.clone_mode(False, True)
    ok = all(q.grad is not None and float(q.grad.abs().sum()) > 0
             for q in p.clone.parameters()) and \
        all(q.grad is None and not q.requires_grad for q in st.model.parameters()) and \
        all(q.grad is None for q in p.head.parameters()) and not st.model.training
    check("tiny model: the clone loss reaches the planner through the frozen model, and no "
          "parameter of the model gets a gradient", ok)

    z = torch.randn(2, 64)
    e0 = st._with_prefix(ids, None)
    e1 = st._with_prefix(ids, z)
    with_bos = [st.codec.bos_id] + ids
    e2 = st._with_prefix(with_bos, z)
    place = torch.equal(e1[0, :2], z) and torch.equal(e1[0, 2:], e0[0]) and \
        torch.equal(e2[0, 1:3], z) and torch.equal(e2[0, 3:], e0[0])
    a = st.generate(ids, None, 12, 0.0)
    empty = torch.zeros(0, 64)                      # generation from embeddings, no prefix
    b = st.generate(ids, empty, 12, 0.0)
    with torch.no_grad():
        moved = abs(float(st.clone_nll(ids, target, z * 20) - st.clone_nll(ids, target, None)))
    check("tiny model: the prefix sits in front of the prompt (after a beginning-of-text "
          "token if there is one); generating from embeddings without a prefix equals plain "
          "generation; a prefix changes what the model predicts", place and a == b and moved > 1e-4,
          "%s %s %.1e" % (place, a == b, moved))

    # does stage 1 bring the prefixed model back to the plain one?
    rows = []
    for j in range(6):
        i2 = st.codec.prompt_ids(prompts.chair_turn(train[j], {}, []))[-200:]
        rows.append({"ids": i2, "target": st.codec.text_ids(st.generate(i2, None, 12, 0.0))
                     or [st.codec.end_id], "state": st.state(i2), "kind": "say",
                     "uid": str(j)})
    torch.manual_seed(0)
    p, _ = small_planner(torch, "selfclone", d=64, llm="tiny")
    p.set_stats(torch.stack([r["state"] for r in rows]))
    with torch.no_grad():
        p.up.weight *= 30
    first = step1_selfclone.held_out_nll(st, p, rows)["all"]
    opt = torch.optim.AdamW(p.stage1_parameters(), lr=1e-2)
    for _ in range(40):
        opt.zero_grad()
        for r in rows:
            (st.clone_nll(r["ids"], r["target"], p.prefix(p.clone_action(r["state"])))
             / 6).backward()
        opt.step()
    last = step1_selfclone.held_out_nll(st, p, rows)["all"]
    check("tiny model: fitting the planner lowers the NLL of the model's own utterances",
          last < first - .01, "%.3f -> %.3f" % (first, last))


CHATML = (
    "{% for m in messages %}<|im_start|>{{ m.role }}{{ '\\n' }}"
    "{% if m.role == 'assistant' %}<think>{{ '\\n\\n' }}</think>{{ '\\n\\n' }}{% endif %}"
    "{{ m.content }}<|im_end|>{{ '\\n' }}{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant{{ '\\n' }}"
    "{% if enable_thinking is defined and enable_thinking is false %}"
    "<think>{{ '\\n\\n' }}</think>{{ '\\n\\n' }}{% endif %}{% endif %}")


def folder_checks(torch, train):
    """The path a real model takes: a folder with a tokenizer, a Qwen3-style chat template
    and bfloat16 weights, loaded through llm.HFChat."""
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
    tmp = tempfile.mkdtemp()
    try:
        torch.manual_seed(0)
        Qwen3ForCausalLM(Qwen3Config(
            vocab_size=len(fast), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            max_position_embeddings=32768, eos_token_id=fast.eos_token_id,
            pad_token_id=fast.pad_token_id)).to(torch.bfloat16).save_pretrained(tmp)
        fast.save_pretrained(tmp)
        where = "cpu" if importlib.util.find_spec("accelerate") else None
        st = steering.make(tmp, argparse.Namespace(llm_dtype="bfloat16", llm_device_map=where))
        messages = prompts.chair_turn(train[0], {}, [])
        ids = st.codec.prompt_ids(messages)
        text = st.codec.tok.decode(ids)
        tokens = st.codec.end_id == fast.convert_tokens_to_ids("<|im_end|>") and \
            st.codec.bos_id is None and messages[-1]["content"] in text and \
            text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n") and \
            st.codec.decode(st.target_ids("Anna, go on.", 96)) == "Anna, go on."
        p, _ = small_planner(torch, d=64, llm=tmp)
        p.components = planner_mod.principal_components(st.embedding_matrix(), 8)[0]
        s = st.state(ids)
        st.clone_mode(True, True)
        loss = st.clone_nll(ids, st.target_ids("Anna, go on.", 96), p.prefix(p.clone_action(s)))
        loss.backward()
        st.clone_mode(False, True)
        grads = all(q.grad is not None and bool(torch.isfinite(q.grad).all())
                    for q in p.clone.parameters()) and \
            all(q.grad is None for q in st.model.parameters())
        cfg = config.meeting_config(rl_args(chair_max_tokens=6, advisor_max_tokens=6,
                                            settle_max_tokens=6))
        r, trace = episode.play(train[0], st, cfg, planner=p, which="clone")
        plain = st.generate(ids, None, 8, 0.0) == st.generate(
            ids, torch.zeros(0, 64), 8, 0.0)
        check("a model folder with a Qwen3-style template in bfloat16: prompt, end-of-turn "
              "token, state, clone loss and a steered meeting all work through the real loader",
              tokens and s.dtype == torch.float32 and grads and plain and len(trace) >= 2
              and all(t["dat"]["steered"] for t in r["transcript"] if t["is_chair"]),
              "%s %s %s" % (tokens, grads, plain))
        del st
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ================================================================ parity with common/
def parity(rows, ids):
    parent = os.path.dirname(config.HERE)
    if not os.path.isdir(os.path.join(parent, "common")):
        print("SKIP  comparison with the shared common/ package (not present next to "
              "this folder)")
        return
    sys.path.insert(0, parent)
    import common.data as c_data
    import common.meeting as c_meeting
    import common.mock_llm as c_mock
    import common.prompts as c_prompts
    import common.verifier as c_verifier
    diff = []
    if c_data.split_ids() != ids or \
            [s["uid"] for s in c_data.load_all()] != [s["uid"] for s in rows]:
        diff.append("the split or the scenario order")
    for s in rows:
        gold, revealed, _ = oracle.solve(s)
        half = dict(gold, credited_facts=list(s["private_facts"])[:3])
        for settlement, rev in ((gold, revealed), (half, set()), (None, revealed)):
            if verifier.score(s, settlement, rev) != c_verifier.score(s, settlement, rev):
                diff.append("%s: score" % s["uid"])
        a = meeting.Meeting(s, MockChat(seed=3))
        b = c_meeting.Meeting(s, c_mock.MockChat(seed=3))
        for m in (a, b):
            while True:
                state = m.advance()
                if state == "done":
                    break
                if state == "closing":
                    m.chair_settle()
                    break
                m.chair_speak("Ask for what you need.")
        ra, rb = a.record(), b.record()
        ra["summary"].pop("aux_calls")
        if ra != rb:
            diff.append("%s: a scripted meeting plays out differently" % s["uid"])
        mid = a.transcript[:len(a.transcript) // 2]
        rev = {f: t for f, t in a.revealed.items() if t <= len(mid)}
        for ag in s["agents"]:
            aid = ag["agent_id"]
            for tr, rv in (([], {}), (mid, rev)):
                if aid == s["decision_maker"]:
                    same = prompts.chair_turn(s, rv, tr) == c_prompts.chair_turn(s, rv, tr) \
                        and prompts.chair_settle(s, rv, tr) == \
                        c_prompts.chair_settle(s, rv, tr)
                else:
                    same = prompts.advisor_turn(s, aid, rv, tr) == \
                        c_prompts.advisor_turn(s, aid, rv, tr)
                if not same:
                    diff.append("%s: prompt of %s" % (s["uid"], aid))
    check("same as the shared common/ package on all 1100 scenarios: split, scores, every "
          "participant's prompt, and a scripted meeting turn for turn",
          not diff, "; ".join(diff[:3]))


def main():
    random.seed(0)
    rows, ids, train = data.load_all(), data.split_ids(), data.load("train")
    environment(rows, train, ids)
    rewards(train)
    try:
        import torch
    except Exception as e:  # noqa: BLE001 - a broken install counts as not installed
        torch = None
        print("SKIP  planner, steering and RL: PyTorch is not usable here (%s)" % e)
    if torch is not None:
        planner_checks(torch)
        steering_checks(torch, train)
        rl_checks(torch)
        try:
            import transformers  # noqa: F401
        except Exception as e:  # noqa: BLE001
            print("SKIP  the frozen model: transformers is not usable here (%s)" % e)
        else:
            tiny_checks(torch, train)
            folder_checks(torch, train)
    parity(rows, ids)
    print("%d of %d checks passed" % (sum(RESULTS), len(RESULTS)))
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
