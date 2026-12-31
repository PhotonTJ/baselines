"""gpu_check.py - the worst case of every GPU step, in ~10 minutes, before the long run.

E3 on Vast died 7 hours in because the first long participant backward did not fit. This runs
the real models and the real update functions on the longest inputs config.py allows, checks
that Gemma loads as a text-only model, that the two 12B adapters stay apart and that what is scored is what was sampled, and fails now
if anything is too big or broken. param/run.sh calls it; it writes nothing but its log.
"""
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch

import config
import env
import opd
import prompts
import rl
import train

G = 1024.0 ** 3
FAILS = []
TEXT = ("The crew calendar shows one opening for the full job: Thursday at 09:00, reserved "
        "for 6 hours, at a fixed price of $1,260 including labour and materials. ")


def ok(cond, msg):
    print("  [{}] {}".format("ok" if cond else "FAIL", msg), flush=True)
    if not cond:
        FAILS.append(msg)


def filler(tok, n, start=""):
    """About n tokens of ordinary text."""
    ids = tok(start + TEXT * (n // 20 + 1), add_special_tokens=False).input_ids[:n]
    return tok.decode(ids)


def peak(dev, fn):
    torch.cuda.reset_peak_memory_stats(dev)
    t = time.time()
    out = fn()
    return out, torch.cuda.max_memory_allocated(dev) / G, time.time() - t


def main():
    A, R = config.AGENT, config.ROUTER
    train.setup_devices(print)
    dev = A.DEVICE
    cap = config.HW.VRAM_GIB
    ok(torch.cuda.is_available(), "GPU visible")
    ok(torch.cuda.memory_reserved(dev) / G > cap - 3, "{:.0f} GiB reserved".format(
        torch.cuda.memory_reserved(dev) / G))

    router, agent = opd.RouterLM(R, train=True), rl.AgentLM(A, train=True)
    base = torch.cuda.memory_allocated(dev) / G
    print("  weights: {:.1f} GiB".format(base), flush=True)
    for lm, name in ((router, "router"), (agent, "agent")):
        core = lm.model.base_model.model
        ok(type(core).__name__ == "Gemma3ForCausalLM" and not any(
            "vision" in n for n, _ in core.named_parameters()), name + ": text model only")
        ok(core.lm_head.weight.data_ptr() == core.get_input_embeddings().weight.data_ptr(),
           name + ": lm_head is tied to the embeddings")
        with torch.no_grad():       # an extraction that went wrong still runs, but knows nothing
            ids = lm.tok("<bos>The capital of France is", add_special_tokens=False,
                         return_tensors="pt").input_ids.to(dev)
            top = [lm.tok.decode(int(i)) for i in core(input_ids=ids).logits[0, -1].topk(5).indices]
        ok("Paris" in [t.strip() for t in top], "{}: 'The capital of France is' -> {}".format(name, top))
    P = {"router": [p for p in router.model.parameters() if p.requires_grad],
         "agent": agent.params("agent"), "dm": agent.params("dm")}
    opt = {k: torch.optim.AdamW(v, lr=1e-5) for k, v in P.items()}
    r_sched = torch.optim.lr_scheduler.LambdaLR(opt["router"], lambda s: 1.0)
    size = lambda k: float(sum(p.detach().float().abs().sum() for p in P[k]))   # noqa: E731

    print("\n1. 12B UPDATES at MAX_SEQ_LEN = {}, one adapter at a time".format(A.MAX_SEQ_LEN))
    gen = filler(agent.tok, A.SETTLE_MAX_TOKENS - 20, '{"action": "settle", "settlement": "')
    prompt = filler(agent.tok, A.MAX_SEQ_LEN - A.SETTLE_MAX_TOKENS - 20)
    for who, idle in (("agent", "dm"), ("dm", "agent")):
        before = size(who), size(idle)
        turns = [{"rendered_prompt": prompt, "generation": gen, "span": (0, len(gen)),
                  "advantage": a} for a in (1.0, -0.5)]
        agent.use(idle)         # as after a rollout that ended on the other adapter
        st, pk, s = peak(dev, lambda: train.policy_update(agent, who, turns, opt[who], P[who]))
        ok(st["policy_scored"] == 2 and st["grad_norm"] > 0,
           "{}: both sequences trained on, gradient norm {:.4f}".format(who, st["grad_norm"]))
        ok(size(who) != before[0] and size(idle) == before[1],
           "{}: its weights moved, the {} adapter's did not".format(who, idle))
        ok(pk < 0.9 * cap, "peak {:.1f} of {:.0f} GiB, {:.1f} s per sequence".format(
            pk, cap, s / 2))

    print("\n2. ROUTER UPDATE, three heads, at MAX_TRAIN_LEN = {}".format(R.MAX_TRAIN_LEN))
    n = R.MAX_TRAIN_LEN - R.NOTES_MAX_TOKENS - 300
    long_ = filler(router.tok, n - 900)
    route = [{"user": filler(router.tok, 3000), "options": ["A2", "A3", "A4"], "chosen": c,
              "advantage": a} for c, a in (("A2", 1.0), ("A3", -1.0))]
    comp = router.tok(filler(router.tok, R.NOTES_MAX_TOKENS), add_special_tokens=False,
                      return_tensors="pt").input_ids[0][:R.NOTES_MAX_TOKENS]
    nt = [{"user": long_, "completion_ids": comp, "advantage": a} for a in (1.0, -1.0)]
    recs = [{"student_prompt": long_, "teacher_prompt": filler(router.tok, n, "PRIVILEGED. "),
             "completion_ids": comp, "_advantage": 1.0} for _ in range(2)]
    before = size("router")
    st, pk, s = peak(dev, lambda: train.router_update(router, route, nt, recs, opt["router"],
                                                      r_sched, P["router"]))
    ok((st["route_scored"], st["notes_scored"], st["opd_steps"]) == (2, 2, 2),
       "choices, note updates and distillations were all trained on")
    ok(min(st["g_route"], st["g_notes"], st["g_opd"]) > 0 and size("router") != before,
       "gradient flows from every head: route {g_route:.3f}, notes {g_notes:.3f}, opd "
       "{g_opd:.3f}".format(**st))
    ok(pk < 0.9 * cap, "peak {:.1f} of {:.0f} GiB".format(pk, cap))

    print("\n3. OUT-OF-MEMORY RECOVERY")
    held = []

    def fake_update():
        big = torch.empty(int(4 * G), dtype=torch.uint8, device=dev)
        held.append(torch.cuda.memory_allocated(dev))
        if len(held) == 1:
            torch.empty(int(500 * G), dtype=torch.uint8, device=dev)    # cannot fit
        return big.numel()

    train._update_with_retry(fake_update, router, agent, print)
    ok(len(held) == 2 and held[1] - held[0] < 0.1 * G,
       "the retry starts with the failed attempt's memory freed")

    print("\n4. LONGEST GENERATIONS (full-length outputs forced)")

    def longest(lm, call, size, new, what):
        """The real call at full length. Every one of these is halved on OOM in a run, so a
        miss costs time, not the run; the settlement batch must fit."""
        lm.model.generation_config.min_new_tokens = new
        err = None
        try:
            _, pk, s = peak(dev, call)
        except env._OOM as exc:
            err = str(exc)[:100]
        lm.model.generation_config.min_new_tokens = None
        if err is None:
            ok(True, "{} x {}: peak {:.1f} of {:.0f} GiB, {:.0f} s".format(what, size, pk, cap, s))
        else:
            ok(what != "settlements", "{} x {} does not fit and will be halved: {}".format(
                what, size, err))

    H = config.HW
    p8, p4 = filler(agent.tok, 5000), filler(router.tok, 4600)
    longest(agent, lambda: agent.generate_batch([p8] * H.SETTLE_BATCH, prompts.SYS_AGENT,
                                                A.SETTLE_MAX_TOKENS, who="dm"),
            H.SETTLE_BATCH, A.SETTLE_MAX_TOKENS, "settlements")
    longest(agent, lambda: agent.generate_batch([p8] * H.EVAL_BATCH, prompts.SYS_AGENT,
                                                A.AGENT_MAX_TOKENS),
            H.EVAL_BATCH, A.AGENT_MAX_TOKENS, "participant turns")
    longest(router, lambda: router.write_batch([p4] * H.NOTES_BATCH, R.NOTES_MAX_TOKENS),
            H.NOTES_BATCH, R.NOTES_MAX_TOKENS, "note updates")
    longest(router, lambda: router.choose_batch([p4] * H.EVAL_BATCH, [["A2", "A3"]] * H.EVAL_BATCH),
            H.EVAL_BATCH, None, "speaker choices")

    print("\n5. WHAT IS SCORED IS WHAT WAS SAMPLED")
    router.model.eval()
    sc = env.load_scenarios(config.DATA.TRAIN_PATH, 2)
    users = [prompts.PROFILES["student"].notes_prompt(s, env.notes_mod.Notes(
        s.settlement_schema["decisions"]).render(), [], set(), None) for s in sc]
    with torch.no_grad():
        texts = [router.render(prompts.SYS_ROUTER, u) + opd.ROUTE_PREFIX
                 for u in (users[0], users[0] + users[1])]
        both = torch.softmax(router._next_logits(texts)[0].float(), -1)
        alone = torch.softmax(router._next_logits(texts[:1])[0].float(), -1)
        gap = float((both - alone).abs().max())
        ok(gap < 0.1, "padding does not change the speaker scores (largest gap {:.3f})".format(gap))
        for (text, ids), u in zip(router.write_batch(users, 60), users):
            lp = float(router.completion_logprobs(u, ids)[0].mean())
            ok(lp > -1.5, "note update scored at its own policy: mean log p {:.3f}".format(lp))
        agent.model.eval()
        for who in ("agent", "dm"):
            rd, text = agent.generate_batch([users[0]], prompts.SYS_AGENT, 60, who=who)[0]
            lp = float(agent.token_logprobs(rd, text).mean())
            ok(lp > -2.0, "{} output scored at its own policy: mean log p {:.3f}".format(who, lp))

    print("\n6. SAVED ADAPTERS")
    from safetensors.torch import load_file
    with tempfile.TemporaryDirectory() as tmp:
        agent.save(tmp)
        for who, name in agent.WHO.items():
            f = load_file(os.path.join(tmp, who, "adapter_model.safetensors"))
            live = {n.replace(".{}.".format(name), "."): p for n, p in
                    agent.model.named_parameters() if "lora_" in n and ".{}.".format(name) in n}
            same = set(f) == set(live) and all(
                torch.equal(f[k].float(), live[k].detach().cpu().float()) for k in f)
            ok(same, "{}/ holds exactly the {} adapter ({} tensors)".format(who, who, len(f)))

    print("\nGPU CHECK " + ("PASSED" if not FAILS else "FAILED: " + "; ".join(FAILS)), flush=True)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
