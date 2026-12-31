"""train.py - alternating training of the router, the participants and the settlement writer.
run.py calls it.

    python train.py          (or just: python run.py)

    round  phase   trained                         samples compared (GRPO)        reward
    1, 3   router  next speaker                    4 meetings of a scenario       R_group
                   notes                           4 updates from one state       notes score
                                                   + OPD from the privileged teacher
    2a,4a  agent   every participant turn, and     4 meetings of a scenario,      R_i
                   the DM's turns before it        per participant
                   settles ("agent" LoRA)
    2b,4b  dm      the settlement ("dm" LoRA)      8 settlements of one record    R_DM

SCHEDULE. The 720 training scenarios are shuffled once (seed 42) and cut into 4 disjoint slices
of 180, one per round. Only one part learns per phase; the others play their role, frozen.
Rounds 2 and 4 use their slice twice. Phase a plays 4 meetings per scenario, trains the
participants, and saves every finished meeting (train_records.jsonl). Phase b plays nothing: the
DM writes 8 new settlements for each of those 4 meetings, and each 8 are one GRPO group (32
settlements per scenario, never compared across meetings).
A = (r - mean) / (std + 1e-4) within the group, clipped to +-5. One optimiser step every 8
scenarios (4 in a dm phase) -> 23, 23, 45 steps per round 1, 2a, 2b.

VALIDATION. Before training and after every phase the whole system plays the 45 validation
scenarios. The phase with the highest mean share of checks passed is kept in ckpt/best, and
that is what is tested. The test set is never used for this.

CRASHES. After every optimiser step the three adapters, their AdamW states, the LR schedule,
every RNG and the byte size of every output file are committed atomically to ckpt/latest
(resume.py). On restart the outputs are cut back to those sizes and the run continues from
the next scenario. A checkpoint from a different configuration is refused (EXIT_FATAL).
"""

from __future__ import annotations

import csv
import gc
import json
import math
import os
import random
import sys
import time
import warnings

warnings.filterwarnings(
    "ignore", message=r".*torch\.cpu\.amp\.autocast.*", category=FutureWarning)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

import torch

import config
import env
import opd
import resume
import rl
import ttpo

C_R, C_A, C_G, C_S = config.ROUTER, config.AGENT, config.GRPO, config.SCHED


# ============================================================
# LOGGING
# ============================================================

class Tee:
    def __init__(self, path, append=False):
        self.f = open(path, "a" if append else "w", encoding="utf-8")

    def __call__(self, msg=""):
        print(msg, flush=True)
        self.f.write(str(msg) + "\n")
        self.f.flush()

    def close(self):
        self.f.close()


def _num(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if x != x else x


def _mean(vals):
    vals = [x for x in (_num(v) for v in vals) if x is not None]
    return (sum(vals) / len(vals)) if vals else float("nan")


def _clip(v, n):
    s = "" if v is None else str(v)
    return s if len(s) <= n else s[:n] + "...[clipped]"


def _r(x, p=4):
    return "" if x != x else round(x, p)


# ============================================================
# DEVICES
# ============================================================

def setup_devices(log):
    dev = config.device()
    C_R.DEVICE = C_R.DEVICE or dev
    C_A.DEVICE = C_A.DEVICE or dev
    for d in {str(C_R.DEVICE), str(C_A.DEVICE)}:
        config.cap_vram(d)
    if torch.cuda.is_available():
        log("  devices    : router={}  agent={}   ({} CUDA device(s) visible)".format(
            C_R.DEVICE, C_A.DEVICE, torch.cuda.device_count()))
    else:
        log("  devices    : CUDA unavailable -> cpu (only useful for a smoke test)")


def _peak_mem():
    out = {}
    try:
        if torch.cuda.is_available():
            for d in {str(C_R.DEVICE), str(C_A.DEVICE)}:
                if "cuda" in d:
                    out[d] = torch.cuda.max_memory_allocated(d) / (1024.0 ** 3)
    except Exception:                                           # noqa: BLE001
        pass
    return out


# ============================================================
# UPDATES
# ============================================================

def _finite(gnorm, who):
    """False = do not step: one NaN/inf gradient would destroy the adapter for good."""
    if math.isfinite(gnorm):
        return True
    print("    [warn] {} update: gradient norm is {} - optimiser step SKIPPED".format(
        who, gnorm), flush=True)
    return False


def _report_dropped(n, total, what):
    """Samples over the length limits vanish from training; say so instead of hiding it."""
    if n:
        print("    [warn] {} of {} {} dropped (longer than MAX_SEQ_LEN / MAX_TRAIN_LEN)".format(
            n, total, what), flush=True)


def _raw_gnorm(params):
    tot = 0.0
    for prm in params:
        if prm.grad is not None:
            tot += float(prm.grad.detach().float().pow(2).sum())
    return tot ** 0.5


def _gnorm(params, clip):
    try:
        return float(torch.nn.utils.clip_grad_norm_(params, clip))
    except (TypeError, ValueError):
        return float("nan")


def _nan():
    return float("nan")


def _rl_backward(items, logprobs, scale=1.0):
    """GRPO backward over `items`, one at a time (each graph is freed at once). logprobs(tr) ->
    (per-token log pi with grad, entropy or None) or None if the item cannot be scored."""
    scored = [x for x in items if abs(x.get("advantage", 0.0)) > 1e-9]
    out = {"n": 0, "tok": 0, "neg": 0, "logp": 0.0, "mask": 0.0, "all": len(scored)}
    for tr in scored:
        got = logprobs(tr)
        if got is None or got[0].numel() == 0:
            continue
        lp, ent = got
        neg = tr["advantage"] < 0
        mask = (ttpo.confident_error_mask(lp.detach(), ent, C_G.TTPO_KEEP)
                if neg and C_G.TTPO_MASK and ent is not None else None)
        (rl.reinforce_loss(lp, tr["advantage"], mask) * scale / len(scored)).backward()
        tr["n_tokens"] = int(lp.numel())
        tr["logp_mean"] = float(lp.detach().mean())
        tr["masked_frac"] = float(mask.mean()) if mask is not None else 1.0
        out["n"] += 1
        out["tok"] += tr["n_tokens"]
        out["logp"] += tr["logp_mean"]
        if mask is not None:
            out["neg"] += 1
            out["mask"] += tr["masked_frac"]
        del lp, ent, got
    out["logp"] = out["logp"] / out["n"] if out["n"] else _nan()
    out["mask"] = out["mask"] / out["neg"] if out["neg"] else _nan()
    return out


def router_update(router, route_turns, note_turns, opd_steps, optim, sched, params):
    """ONE optimiser step for the router's LoRA, from three heads:

      route   -A * log pi(chosen agent | valid agents)                    R_group
      notes   -A * mean_t log pi(update tokens)                           notes score
      opd     TTPO-weighted forward KL to the privileged teacher, on updates with A > 0

    Each head's gradient is scaled to its SHARE_* length before they are added, so no head
    can drown the others (E5: 96% of the norm was the route head's)."""
    router.model.train()
    acc, norms, stats = None, {}, {}

    def run_head(name, share, fn):
        nonlocal acc
        optim.zero_grad(set_to_none=True)
        stats[name] = fn()
        g = norms[name] = _raw_gnorm(params)
        if not math.isfinite(g):
            raise FloatingPointError(name)
        if g > 1e-9 and share > 0:
            with torch.no_grad():
                if acc is None:
                    acc = [torch.zeros_like(p) for p in params]
                for a, p in zip(acc, params):
                    if p.grad is not None:
                        a.add_(p.grad, alpha=share / g)

    def opd_head():
        steps = [s for s in opd_steps if opd.keep_step(s, C_R)]
        kl, tok, w, n = 0.0, 0, 0.0, 0
        for rec in steps:
            loss, ntok = opd.step_loss(router, rec, C_R)
            if loss is None:
                continue
            (loss / max(ntok, 1) / len(steps)).backward()
            kl, tok, n = kl + float(loss.detach()), tok + ntok, n + 1
            w += rec.get("_mean_token_weight", 1.0)
            del loss
        return {"n": n, "all": len(steps), "tok": tok, "kl": kl / tok if tok else _nan(),
                "w": w / n if n else _nan()}

    gnorm = _nan()
    try:
        run_head("route", C_R.SHARE_ROUTE, lambda: _rl_backward(route_turns, lambda tr: (
            router.choice_logprob(tr["user"], tr["options"], tr["chosen"]), None)))
        run_head("notes", C_R.SHARE_NOTES, lambda: _rl_backward(note_turns, lambda tr:
                 router.completion_logprobs(tr["user"], tr["completion_ids"])))
        run_head("opd", C_R.SHARE_OPD, opd_head)
        if acc is not None:
            for p, a in zip(params, acc):
                p.grad = a
            gnorm = _gnorm(params, C_S.GRAD_CLIP)
            if _finite(gnorm, "router"):
                optim.step()
                sched.step()
    except FloatingPointError as exc:
        _finite(_nan(), "router ({} head)".format(exc))
    optim.zero_grad(set_to_none=True)
    for k, what in (("route", "routes"), ("notes", "note updates"), ("opd", "distillations")):
        if k in stats:
            _report_dropped(stats[k]["all"] - stats[k]["n"], stats[k]["all"], what)
    empty = {"n": 0, "tok": 0, "logp": _nan(), "kl": _nan(), "w": _nan()}
    ro, no, op = (stats.get(k, empty) for k in ("route", "notes", "opd"))
    return {"grad_norm": gnorm, "g_route": norms.get("route", _nan()),
            "g_notes": norms.get("notes", _nan()), "g_opd": norms.get("opd", _nan()),
            "route_scored": ro["n"], "route_logp": ro["logp"],
            "notes_scored": no["n"], "notes_tok": no["tok"], "notes_logp": no["logp"],
            "opd_steps": op["n"], "opd_pool": len(opd_steps), "opd_tok": op["tok"],
            "kl_notes": op["kl"], "tok_weight": op["w"]}


def policy_update(agent, who, turns, optim, params):
    """ONE optimiser step for one participant-model adapter: who = "agent" (participant turns) or "dm"
    (settlements)."""
    agent.use(who)
    optim.zero_grad(set_to_none=True)
    agent.model.train()

    def logprobs(tr):
        out = agent.token_logprobs(tr["rendered_prompt"], tr["generation"], span=tr["span"],
                                   with_grad=True, want_entropy=True)
        return out

    st = _rl_backward([x for x in turns if x.get("span")], logprobs)
    _report_dropped(st["all"] - st["n"], st["all"],
                    "settlements" if who == "dm" else "participant turns")
    gnorm = _nan()
    if st["n"]:
        gnorm = _gnorm(params, C_S.GRAD_CLIP)
        if _finite(gnorm, who):
            optim.step()
    optim.zero_grad(set_to_none=True)
    return {"grad_norm": gnorm, "policy_scored": st["n"], "policy_tok": st["tok"],
            "policy_neg": st["neg"], "masked_frac": st["mask"], "logp_mean": st["logp"]}


def _update_with_retry(fn, router, agent, log, *args):
    """An OOM in the backward leaves nothing applied (the optimiser steps last), so one
    retry is safe. It runs OUTSIDE the except block: inside it the exception's traceback keeps
    the failed attempt's graph alive, and the retry would run out of memory again."""
    try:
        return fn(*args)
    except env._OOM as exc:
        log("    [update OOM] {} - freeing memory, retrying once".format(str(exc)[:160]))
    gc.collect()
    env._empty_cache(router, agent)
    return fn(*args)


# ============================================================
# CSV
# ============================================================

AGG_KEYS = ["checks_frac", "settle_checks_mean", "success", "field_passed", "commit_passed",
            "prov_passed", "settled", "settle_unreadable", "turns_used", "handover", "reveals",
            "required_frac", "all_required", "trap_frac", "said_aloud", "free_while_holding",
            "invalid_actions", "revealed_required_cited", "own_decisive_cited",
            "revealed_trap_cited", "any_trap_cited", "dm_turns", "dm_free", "dm_reveals",
            "routing_precision_req", "notes_score", "notes_right_frac", "notes_wrong_frac",
            "notes_missed_frac", "notes_needless", "notes_changed_frac", "notes_retried",
            "notes_failed", "notes_leak_max", "dm_reward", "dm_reward_std", "train_reward",
            "mean_agent_reward"]

STEP_COLS = (["round", "phase", "gstep", "scenarios", "episodes", "groups", "degenerate_frac",
              "group_std", "low_std_frac", "adv_saturated", "grad_norm",
              "g_route", "g_notes", "g_opd", "route_scored", "route_logp",
              "notes_scored", "notes_tok", "notes_logp",
              "opd_steps", "opd_pool", "opd_tok", "kl_notes", "tok_weight",
              "policy_scored", "policy_tok", "policy_neg", "masked_frac", "logp_mean"]
             + AGG_KEYS + ["peak_gib", "secs"])

ROUND_COLS = ["round", "phase", "scenarios", "episodes", "degenerate_frac"] + AGG_KEYS + [
    "hours"]

VAL_COLS = ["round", "phase", "n", "score", "best"] + AGG_KEYS + ["minutes"]


def _agg(summaries):
    return {k: _r(_mean([s.get(k) for s in summaries])) for k in AGG_KEYS}


# ============================================================
# CHECKPOINTS
# ============================================================

def _knobs(cls):
    return {k: v for k, v in vars(cls).items() if k.isupper()}


def _fingerprint(n_train):
    """What a checkpoint must agree with before it is resumed: every setting that shapes the
    training data, the reward or the update."""
    skip = ("DEVICE",)
    fp = {"train_file": os.path.basename(config.DATA.TRAIN_PATH), "n_train": n_train,
          "seed": config.RUN.SEED}
    for c in (C_R, C_A, C_G, C_S, config.ENV, config.REWARD, config.COST, config.SETTLE,
              config.NOTES, config.PROMPT, config.MATCH):
        fp[c.__name__] = {k: v for k, v in _knobs(c).items() if k not in skip}
    return json.loads(json.dumps(fp))           # as it will look when read back


def _rng_state():
    st = {"python": random.getstate(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def _set_rng_state(st, log):
    try:
        random.setstate(st["python"])
        torch.set_rng_state(st["torch"])
        if st.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(st["cuda"])
    except Exception as exc:                                    # noqa: BLE001
        log("  [resume] RNG state not restored ({}: {})".format(type(exc).__name__, exc))


def _torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def save_adapters(router, agent, root):
    """root/router/, root/agent/, root/dm/"""
    router.save(os.path.join(root, "router"))
    agent.save(root)


def save_checkpoint(router, agent, optims, r_sched, state):
    """Three adapters, three AdamW states, the LR schedule and every RNG as ONE commit.
    state.json is written last and marks the directory complete."""
    final = os.path.join(config.CKPT_DIR, "latest")
    tmp = final + ".tmp"
    resume.fresh_dir(tmp)
    save_adapters(router, agent, tmp)
    torch.save({"optims": {k: o.state_dict() for k, o in optims.items()},
                "r_sched": r_sched.state_dict(), "rng": _rng_state()},
               os.path.join(tmp, "trainer.pt"))
    resume.write_json_atomic(os.path.join(tmp, "state.json"), state)
    resume.fsync_tree(tmp)
    resume.commit_dir(tmp, final)


def save_named(router, agent, name, info):
    """ckpt/<name>/ with the three adapters: round1, round2a, round2b, ... and best."""
    final = os.path.join(config.CKPT_DIR, name)
    tmp = final + ".tmp"
    resume.fresh_dir(tmp)
    save_adapters(router, agent, tmp)
    resume.write_json_atomic(os.path.join(tmp, "state.json"), info)
    resume.fsync_tree(tmp)
    resume.commit_dir(tmp, final)


def validate(router, agent, scens, seed):
    """The whole system on the validation scenarios. (score, summaries); the score is the mean
    share of official checks passed over SETTLE.N_VAL settlements per meeting. The sampling
    seed is the same every time, and training's RNG is left as it was."""
    keep = _rng_state()
    random.seed(seed)
    torch.manual_seed(seed)
    try:
        res = env.run_batch(scens, router, agent, None, config.SETTLE.N_VAL,
                            chunk=config.HW.EVAL_BATCH)
    finally:
        _set_rng_state(keep, print)
    sums = [r["summary"] for r in res]
    return _mean([s["settle_checks_mean"] for s in sums]), sums


def _fatal(log, msg):
    log("")
    log("[FATAL] " + msg)
    log.close()
    sys.exit(resume.EXIT_FATAL)


# ============================================================
# MAIN
# ============================================================

class Groups:
    """Running statistics of the GRPO groups of one round (saved in the checkpoint)."""

    def __init__(self, d=None):
        self.d = d or {"groups": 0, "degen": 0, "lowstd": 0, "satur": 0, "advs": 0, "stds": []}

    def advantages(self, rewards):
        d = self.d
        adv = rl.group_advantages(rewards, clip=C_G.ADV_CLIP)
        d["groups"] += 1
        if rl.degenerate(rewards):
            d["degen"] += 1
        else:
            sd = rl.group_std(rewards)
            d["stds"].append(round(sd, 5))
            d["lowstd"] += int(sd < C_G.LOW_STD_THRESH)
        d["satur"] += sum(1 for a in adv if abs(a) >= C_G.ADV_CLIP - 1e-9)
        d["advs"] += len(adv)
        return adv

    def cols(self):
        d = self.d
        return {"groups": d["groups"],
                "degenerate_frac": round(d["degen"] / max(d["groups"], 1), 4),
                "group_std": _r(_mean(d["stds"])) if d["stds"] else "",
                "low_std_frac": round(d["lowstd"] / max(len(d["stds"]), 1), 4),
                "adv_saturated": round(d["satur"] / max(d["advs"], 1), 4)}


def collect(phase, group, stats):
    """One scenario's meetings -> the samples this phase trains on, with their advantages."""
    out = {"route": [], "notes": [], "opd": [], "policy": []}

    def assign(items, who):
        advs = stats.advantages([x["train_reward"] for x in items]) if who == "dm" else (
            rl.group_advantages([x["train_reward"] for x in items], clip=C_G.ADV_CLIP))
        mean = sum(x["train_reward"] for x in items) / len(items)
        for x, a in zip(items, advs):
            x.update({"advantage": a, "group_mean": mean, "who": who})

    if phase == "dm":                       # 8 settlements of one record, 4 records
        for g in group:
            if len(g["dm_group"]) > 1:
                assign(g["dm_group"], "dm")
                out["policy"] += g["dm_group"]
        return out

    rewards = [g["summary"]["train_reward"] for g in group]
    advs = stats.advantages(rewards)
    mean = sum(rewards) / len(rewards)
    if phase == "agent":                    # each participant on its own R_i
        per = (rl.agent_group_advantages(group, clip=C_G.ADV_CLIP)
               if config.COST.PER_AGENT_ADVANTAGE else {})
        for k, (g, a) in enumerate(zip(group, advs)):
            for tr in g["agent_turns"]:
                aa, am = (per[tr["agent_id"]][0][k], per[tr["agent_id"]][1]) if per else (a, mean)
                tr.update({"advantage": aa, "group_mean": am, "who": "agent"})
                out["policy"].append(tr)
        return out

    for g, a in zip(group, advs):           # router
        for tr in g["route_turns"]:
            tr.update({"advantage": a, "group_mean": mean, "who": "router"})
            out["route"].append(tr)
        for ng in g["note_groups"]:         # updates sampled from the same state
            assign(ng, "notes")
            out["notes"] += ng
        for st in g["note_steps"]:          # OPD: the update that was used
            st["_advantage"] = st["group"][0]["advantage"] if "group" in st else a
            out["opd"].append(st)
    return out


def main():
    os.makedirs(config.TRAIN_DIR, exist_ok=True)
    os.makedirs(config.CKPT_DIR, exist_ok=True)

    ck = (resume.committed_dir(os.path.join(config.CKPT_DIR, "latest"))
          if config.RUN.RESUME else None)
    saved = resume.read_json(os.path.join(ck, "state.json")) if ck else None
    resuming = saved is not None
    log = Tee(os.path.join(config.TRAIN_DIR, "train.log"), append=resuming)

    try:
        scenarios = env.load_scenarios(config.DATA.TRAIN_PATH, config.DATA.N_TRAIN)
        val = env.load_scenarios(config.DATA.VAL_PATH, config.DATA.N_VAL)
        held_out = env.load_scenarios(config.DATA.TEST_PATH)
    except (OSError, ValueError, TypeError) as exc:
        _fatal(log, "cannot load the data: {}: {}".format(type(exc).__name__, exc))
    u = [{s.uid for s in x} for x in (scenarios, val, held_out)]
    if u[0] & u[1] or u[0] & u[2] or u[1] & u[2]:
        _fatal(log, "the train, validation and test files share scenarios")

    fp = _fingerprint(len(scenarios))
    if resuming:
        if saved.get("fingerprint") != fp:
            old = saved.get("fingerprint") or {}
            diff = [k for k in sorted(set(old) | set(fp)) if old.get(k) != fp.get(k)]
            _fatal(log, "checkpoint {} belongs to a different configuration (different: {}).\n"
                        "  Restore config.py, or set RUN.NAME to a new name.".format(ck, diff))
        if saved.get("done"):
            log("Training already complete (gstep={}). Checkpoint: {}".format(
                saved["gstep"], ck))
            log.close()
            return
    state = saved or {"round": 0, "idx": 0, "gstep": 0}

    random.seed(config.RUN.SEED)
    torch.manual_seed(config.RUN.SEED)

    # ---- the partition: contiguous slices of one fixed shuffle, one per round ----
    order = list(range(len(scenarios)))
    random.Random(config.RUN.SEED).shuffle(order)
    n_ph = len(C_S.PHASES)
    n_rd = n_ph - C_S.PHASES.count("dm")        # a dm phase reuses the slice before it
    per = len(order) // n_rd
    cuts = [[scenarios[i] for i in order[k * per:(k + 1) * per]] for k in range(n_rd)]
    cuts[-1] += [scenarios[i] for i in order[n_rd * per:]]
    slices = []
    for p in C_S.PHASES:
        slices.append(slices[-1] if p == "dm" else cuts.pop(0))
    n_eps = sum(len(s) * C_S.MEETINGS for s, p in zip(slices, C_S.PHASES) if p != "dm")

    R = config.REWARD
    log("=" * 78)
    log("E6 TRAINING   {}   (GRPO + OPD, alternating)".format(config.RUN.NAME))
    log("=" * 78)
    if resuming:
        log("  RESUMING   : round {} at scenario {}, gstep {}   <- {}".format(
            C_S.LABELS[state["round"]], state["idx"], state["gstep"], ck))
    log("  router     : {}  LoRA r={}  lr={}  T={}".format(
        C_R.MODEL, C_R.LORA_R, C_R.LR, C_R.TEMPERATURE))
    log("  12B        : {}  two LoRAs r={}  lr agent={} dm={}  T={}".format(
        C_A.MODEL, C_A.LORA_R, C_A.LR, C_A.DM_LR, C_A.TEMPERATURE))
    log("  R_DM       : {} S + {} Cd + {} Cm + {} P + {} Q^{} - {} x decoys cited (first {} "
        "commitments graded)".format(
            R.SUCCESS, R.DECISION, R.COMMITMENT, R.PROVENANCE, R.COMPLETE, R.COMPLETE_POW,
            R.DECOY, R.MAX_COMMITMENTS))
    log("  R_group    : mean R_DM of {} settlements {:+} x turns".format(
        config.SETTLE.N_TRAIN, R.TURN))
    log("  R_i        : R_group - {} x sum (c_f - 1)/4 over facts i revealed or said aloud".format(
        config.COST.LAMBDA))
    log("  notes      : +1 right, -1 wrong or needless, {} left open though decidable; {} "
        "samples at {:.0%} of the updates".format(
            config.NOTES.LEFT_OPEN, config.NOTES.BRANCH, config.NOTES.BRANCH_P))
    log("  data       : {} train   {} validation   {} test (eval only)   seed={}".format(
        len(scenarios), len(val), len(held_out), config.RUN.SEED))
    log("  rounds     : {}  ({} scenarios x {} meetings each; a dm phase reuses the meetings "
        "before it)".format(" -> ".join("{} {}".format(a, b) for a, b in zip(
            C_S.LABELS, C_S.PHASES)), per, C_S.MEETINGS))
    log("  opt steps  : {}   {} meetings in all".format(", ".join("{}: {}".format(
        a, -(-len(s) // C_S.SCENARIOS_PER_STEP[p]))
        for a, p, s in zip(C_S.LABELS, C_S.PHASES, slices)), n_eps))
    setup_devices(log)
    log("=" * 78)

    load = lambda k: os.path.join(ck, k) if resuming else None  # noqa: E731
    router = opd.RouterLM(C_R, train=True, adapter_path=load("router"))
    agent = rl.AgentLM(C_A, train=True, adapter_path=load("agent"), dm_path=load("dm"))

    must = config.RUN.PREFLIGHT_ABORT and not resuming
    if not env.preflight(router, agent, scenarios, log, must) and must:
        _fatal(log, "preflight failed - see above. Nothing was trained.")

    params = {"router": [p for p in router.model.parameters() if p.requires_grad],
              "agent": agent.params("agent"), "dm": agent.params("dm")}
    optims = {"router": torch.optim.AdamW(params["router"], lr=C_R.LR),
              "agent": torch.optim.AdamW(params["agent"], lr=C_A.LR),
              "dm": torch.optim.AdamW(params["dm"], lr=C_A.DM_LR)}
    r_sched = torch.optim.lr_scheduler.LambdaLR(
        optims["router"], lambda s: min(1.0, (s + 1) / max(1, C_R.WARMUP)))
    if resuming:
        blob = _torch_load(os.path.join(ck, "trainer.pt"))
        for k, o in optims.items():
            o.load_state_dict(blob["optims"][k])
        r_sched.load_state_dict(blob["r_sched"])
        _set_rng_state(blob["rng"], log)
        del blob
        log("  [resume] adapters, AdamW moments, LR schedule and RNG state restored")

    # ---- output files; on resume each is cut back to its size at the checkpoint ----
    names = {"step": ("train_steps.csv", STEP_COLS),
             "round": ("train_rounds.csv", ROUND_COLS),
             "val": ("validation.csv", VAL_COLS),
             "vsum": ("validation_episodes.csv", ["round", "phase"] + env.SUM_COLS),
             "sum": ("train_episodes.csv", ["round", "phase"] + env.SUM_COLS),
             "turn": ("train_turns.csv", env.TURN_COLS),
             "span": ("train_rl_spans.csv", env.RL_TURN_COLS),
             "rec": ("train_records.jsonl", None),      # finished meetings, for the dm phases
             "ep": ("episodes.jsonl", None)}
    files, writers = {}, {}
    for key, (fname, cols) in names.items():
        path = os.path.join(config.TRAIN_DIR, fname)
        if resuming and key in saved.get("offsets", {}):
            resume.truncate(path, saved["offsets"][key])
        keep = resuming and os.path.exists(path) and os.path.getsize(path) > 0
        files[key] = open(path, "a" if keep else "w", encoding="utf-8",
                          newline="" if cols else None)
        if cols:
            writers[key] = csv.DictWriter(files[key], fieldnames=cols,
                                          quoting=csv.QUOTE_ALL, extrasaction="ignore")
            if not keep:
                writers[key].writeheader()

    t_start = time.time()
    elapsed0 = float(state.get("elapsed", 0.0))
    gstep = state["gstep"]
    consec_fail = 0
    skipped = list(state.get("skipped", []))
    best = state.get("best") or {}

    def clip_row(d, cols, **extra):
        return dict({k: _clip(d.get(k), config.RUN.CSV_MAX_CHARS) for k in cols}, **extra)

    def commit(rnd_next, idx, acc, done=False):
        save_checkpoint(router, agent, optims, r_sched, {
            "round": rnd_next, "idx": idx, "gstep": gstep, "done": done, "best": best,
            "fingerprint": fp, "offsets": resume.sizes(files), "acc": acc,
            "elapsed": elapsed0 + time.time() - t_start, "skipped": skipped})

    def run_validation(done_rounds, phase):
        """Score the system as it is now; from the first phase on, keep the best in ckpt/best."""
        nonlocal best
        t0 = time.time()
        score, sums = validate(router, agent, val, config.RUN.SEED)
        label = C_S.LABELS[done_rounds - 1] if done_rounds else "0"
        is_best = done_rounds > 0 and score > best.get("score", float("-inf"))
        if is_best:
            best = {"round": done_rounds, "label": label, "phase": phase, "score": round(score, 6)}
            save_named(router, agent, "best", dict(best, done=True))
        writers["val"].writerow(dict(_agg(sums), round=label, phase=phase, n=len(sums),
                                     score=round(score, 4), best=int(is_best),
                                     minutes=round((time.time() - t0) / 60, 1)))
        for s in sums:
            writers["vsum"].writerow(clip_row(s, env.SUM_COLS, round=label, phase=phase))
        a = _agg(sums)
        log("== VALIDATION after round {} ({}): checks={:.4f}{} | required={} notes right={} "
            "commit={} own cited={} decoys cited={} | {:.1f} min ==".format(
                label, phase, score, "  <- best so far" if is_best else "",
                a["required_frac"], a["notes_right_frac"], a["commit_passed"],
                a["own_decisive_cited"], a["any_trap_cited"], (time.time() - t0) / 60))

    if not state.get("best") and state["round"] == 0 and state["idx"] == 0:
        run_validation(0, "untrained")

    def load_records(rnd):
        """{uid: its saved meetings} from the agent phase just before dm phase `rnd`."""
        files["rec"].flush()
        out = {}
        with open(os.path.join(config.TRAIN_DIR, "train_records.jsonl"), encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                if rec["round"] == C_S.LABELS[rnd - 1]:
                    out.setdefault(rec["uid"], []).append(rec)
        return out

    # Scenarios per lockstep rollout call: the largest divisor of SCENARIOS_PER_STEP that
    # fits in ROLLOUT_BATCH, so every optimiser-step boundary falls at the end of a call.
    # A dm phase plays no meeting; its settlements are chunked by SETTLE_BATCH.
    for rnd in range(state["round"], n_ph):
        phase, batch = C_S.PHASES[rnd], slices[rnd]
        label, per_step, n_meet = C_S.LABELS[rnd], C_S.SCENARIOS_PER_STEP[phase], C_S.MEETINGS
        cap = per_step if phase == "dm" else max(1, config.HW.ROLLOUT_BATCH // n_meet)
        per_call = max(d for d in range(1, per_step + 1) if per_step % d == 0 and d <= cap)
        records = load_records(rnd) if phase == "dm" else {}
        here = rnd == state["round"]
        start_i = state["idx"] if here else 0
        acc = (state.get("acc") if here else None) or {}

        log("")
        log("-" * 78)
        log("ROUND {}   phase={}   {} scenarios x {} {}meetings x {} settlements{}".format(
            label, phase.upper(), len(batch), n_meet, "saved " if phase == "dm" else "",
            config.SETTLE.N_TRAIN,
            "   (resuming at {})".format(start_i) if start_i else ""))
        log("  training : {}".format({
            "router": "next speaker (GRPO) + notes (GRPO + OPD)",
            "dm": "settlements, the dm LoRA (GRPO)",
            "agent": "participant turns, the agent LoRA (GRPO)"}[phase]))
        log("-" * 78)

        if phase == "dm":
            lost = [s_.uid for s_ in batch if s_.uid not in records]
            if any(len(v) != n_meet for v in records.values()):
                raise RuntimeError("train_records.jsonl does not hold {} meetings per scenario "
                                   "for round {}".format(n_meet, C_S.LABELS[rnd - 1]))
            log("  meetings : {} saved in round {}{}".format(
                sum(map(len, records.values())), C_S.LABELS[rnd - 1],
                "; none for uids {} (skipped there)".format(lost) if lost else ""))

        r_t0 = time.time() - float(acc.get("secs", 0.0))
        round_sums, stats = acc.get("sums", []), Groups(acc.get("groups"))
        pend = {"route": [], "notes": [], "opd": [], "policy": []}
        pending_sum = []
        s_t0 = time.time()
        acc_now = lambda: {"sums": round_sums, "groups": stats.d,       # noqa: E731
                           "secs": time.time() - r_t0}

        for blk in range(start_i, len(batch), per_call):
            chunk_scens = batch[blk:blk + per_call]
            end = blk + len(chunk_scens)
            groups = None
            for attempt in range(1 + C_S.CHUNK_RETRIES):
                try:
                    if phase == "dm":
                        have = [s_ for s_ in chunk_scens if s_.uid in records]
                        flat = env.settle_records(
                            [s_ for s_ in have for _ in range(n_meet)],
                            [x for s_ in have for x in records[s_.uid]],
                            router, agent, config.SETTLE.N_TRAIN)
                        groups = [flat[k:k + n_meet] for k in range(0, len(flat), n_meet)]
                    else:
                        groups = env.run_groups(chunk_scens, router, agent, n_meet,
                                                record=phase, n_settle=config.SETTLE.N_TRAIN,
                                                chunk=config.HW.ROLLOUT_BATCH)
                    break
                except Exception as exc:                        # noqa: BLE001
                    log("    [chunk error {}/{}] uids={} {}: {}".format(
                        attempt + 1, 1 + C_S.CHUNK_RETRIES,
                        [s_.uid for s_ in chunk_scens], type(exc).__name__, str(exc)[:300]))
                    env._empty_cache(router, agent)
            if groups is None:
                consec_fail += 1
                if consec_fail >= C_S.MAX_CONSEC_FAILS:
                    raise RuntimeError(
                        "{} rollout chunks failed in a row - exiting so run.py restarts "
                        "from the last checkpoint".format(consec_fail))
                log("    [SKIP] uids={}".format([s_.uid for s_ in chunk_scens]))
                skipped.extend(s_.uid for s_ in chunk_scens)
                groups = []         # fall through: a skip that ends a step still closes it
            else:
                consec_fail = 0

            for group in groups:
                for k, v in collect(phase, group, stats).items():
                    pend[k] += v
                for g in group:
                    round_sums.append(g["summary"])
                    pending_sum.append(g["summary"])
                    writers["sum"].writerow(clip_row(g["summary"], env.SUM_COLS, round=label,
                                                     phase=phase))
                    if phase == "agent":
                        files["rec"].write(json.dumps(dict(g["settle_record"], round=label),
                                                      ensure_ascii=False) + "\n")
                    for r in g["rows"]:
                        writers["turn"].writerow(clip_row(r, env.TURN_COLS))
                    if config.RUN.LOG_EPISODES:
                        files["ep"].write(json.dumps(dict(g["episode"], round=label, phase=phase),
                                                     ensure_ascii=False) + "\n")

            # ---- optimiser step: every SCENARIOS_PER_STEP scenarios, and at phase end ----
            if not (end % per_step == 0 or end == len(batch)):
                continue
            if not pending_sum:                 # the whole step was skipped
                commit(rnd, end, acc_now())
                continue
            gstep += 1
            if phase == "router":
                st = _update_with_retry(router_update, router, agent, log, router,
                                        pend["route"], pend["notes"], pend["opd"],
                                        optims["router"], r_sched, params["router"])
            else:
                st = _update_with_retry(policy_update, router, agent, log, agent, phase,
                                        pend["policy"], optims[phase], params[phase])
            for tr in pend["route"] + pend["notes"] + pend["policy"]:
                writers["span"].writerow(dict(env.rl_turn_row(tr), round=label, phase=phase,
                                              gstep=gstep))

            pk = _peak_mem()
            row = dict(_agg(pending_sum), round=label, phase=phase, gstep=gstep,
                       scenarios=len(pending_sum) // n_meet, episodes=len(pending_sum),
                       peak_gib=round(max(pk.values()), 2) if pk else "",
                       secs=round(time.time() - s_t0, 1), **stats.cols())
            row.update({k: (_r(v) if isinstance(v, float) else v) for k, v in st.items()})
            writers["step"].writerow(row)
            for f in files.values():
                f.flush()
            head = ("|g| route={:.3f} notes={:.3f} opd={:.3f} n={}/{}/{} kl={:.4f}".format(
                st["g_route"], st["g_notes"], st["g_opd"], st["route_scored"],
                st["notes_scored"], st["opd_steps"], st["kl_notes"]) if phase == "router" else
                "|g|={:.4f} logp={:.3f} n={} (neg {})".format(
                    st["grad_norm"], st["logp_mean"], st["policy_scored"], st["policy_neg"]))
            log("[r{} {} {}/{}] {} | R={:+.3f} R_DM={:+.3f} sd={} | checks={} succ={} req={} "
                "commit={} notes={} decoy={} | {}s".format(
                    label, phase[:3], end, len(batch), head, _mean(
                        [s["train_reward"] for s in pending_sum]), _num(row["dm_reward"]) or 0.0,
                    row["dm_reward_std"], row["settle_checks_mean"], row["success"],
                    row["required_frac"], row["commit_passed"], row["notes_right_frac"],
                    row["any_trap_cited"], row["secs"]))
            if gstep == 1:
                per_ep = row["secs"] / max(len(pending_sum), 1)
                log("  [projection] {:.1f}s per meeting -> {} meetings ~= {:.1f}h, plus the dm "
                    "phases and {} validations".format(per_ep, n_eps, per_ep * n_eps / 3600.0, n_ph))

            pend = {k: [] for k in pend}
            pending_sum = []
            s_t0 = time.time()
            commit(rnd, end, acc_now())
            if config.SMOKE and gstep == 3:         # the rehearsal's one deliberate crash:
                # in the middle of round 2b, so the saved meetings are read again on resume
                marker = config.path("crash_test_done")
                if not os.path.exists(marker):
                    open(marker, "w").close()
                    log("  [smoke] deliberate crash after step 3: run.py must resume from here")
                    os._exit(1)
            router.release()
            agent.release()

        # ---- end of round ----
        save_named(router, agent, "round" + label, {"round": rnd + 1, "label": label,
                                                     "phase": phase})
        rrow = dict(_agg(round_sums), round=label, phase=phase, scenarios=len(batch),
                    episodes=len(round_sums), hours=round((time.time() - r_t0) / 3600.0, 3),
                    degenerate_frac=stats.cols()["degenerate_frac"])
        writers["round"].writerow(rrow)
        log("-- round {} ({}) done in {:.2f}h: checks={} required={} notes right={} R_DM={} "
            "degenerate groups={} --".format(
                label, phase, rrow["hours"], rrow["settle_checks_mean"],
                rrow["required_frac"], rrow["notes_right_frac"], rrow["dm_reward"],
                rrow["degenerate_frac"]))
        run_validation(rnd + 1, phase)
        commit(rnd + 1, 0, None, done=(rnd + 1 == n_ph))

    for f in files.values():
        f.close()
    log("")
    log("DONE in {:.2f}h   gstep={}".format((elapsed0 + time.time() - t_start) / 3600.0, gstep))
    if skipped:
        log("  skipped {} scenario(s) after repeated rollout errors: {}".format(
            len(skipped), skipped))
    log("  best on validation : after round {label} ({phase}), checks {score:.4f} -> "
        "ckpt/best".format(**best))
    log("  every phase        : {}/round{}".format(config.CKPT_DIR, ", ".join(C_S.LABELS)))
    log("  curves             : {}/train_steps.csv, validation.csv".format(config.TRAIN_DIR))
    log.close()


if __name__ == "__main__":
    main()
