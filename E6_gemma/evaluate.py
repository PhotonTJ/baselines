"""evaluate.py - run one arm on the test set. run.py calls it for the first two.

    python evaluate.py baseline     Gemma-3-4B router + Gemma-3-12B, no LoRA
    python evaluate.py trained      ckpt/best: the phase with the highest validation score
    python evaluate.py last         ckpt/latest: the adapters after the last phase (optional)

Every arm uses the same environment, prompts, official grading and test file (data/test.json,
335 = 135 seen + 200 unseen), one meeting and one settlement per scenario at the training
temperatures, and the blind router prompts (asserted below). The baseline needs no checkpoint:
a LoRA's B matrix starts at zero and the adapters are also switched off, so it is exactly the
untrained system.

Writes to runs/<NAME>/eval/:
    <arm>_scenarios.csv     one row per scenario (env.SUM_COLS)
    <arm>_turns.csv         one row per turn
    <arm>_episodes.jsonl    full transcripts, settlements, soft and strict check results
    <arm>_progress.json     resume state (fingerprint, done uids, file sizes)
    <arm>_done.json         written when the arm is complete; run.py checks for it

CRASHES. Progress is committed after every block of EVAL_BATCH episodes. On restart the
files are cut back to the last commit and only the missing scenarios run. A progress file
from a different configuration (models, adapters, test file, matching, prompts switches)
is discarded and the arm starts over.
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import json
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
import notes
import opd
import prompts
import resume
import rl


class Tee:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, msg=""):
        print(msg, flush=True)
        self.f.write(str(msg) + "\n")
        self.f.flush()

    def close(self):
        self.f.close()


def _clip(v, n):
    s = "" if v is None else str(v)
    return s if len(s) <= n else s[:n] + "...[clipped]"


def _file_sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(arm, ck):
    """Everything that would make a half-finished arm's rows incomparable to new ones."""
    knobs = lambda c: {k: v for k, v in vars(c).items()         # noqa: E731
                       if k.isupper() and k != "DEVICE"}
    fp = {"arm": arm, "n_test": config.DATA.N_TEST, "seed": config.RUN.SEED,
          "test": [os.path.basename(config.DATA.TEST_PATH), _file_sha1(config.DATA.TEST_PATH)],
          "adapters": {k: resume.sha1_adapter(os.path.join(ck, k))
                       for k in ("router", "agent", "dm")} if ck else None,
          "n_settle": config.SETTLE.N_EVAL}
    for c in (config.ROUTER, config.AGENT, config.ENV, config.PROMPT, config.MATCH,
              config.REWARD, config.COST):
        fp[c.__name__] = knobs(c)
    return json.loads(json.dumps(fp))           # as it will look when read back


def assert_blind(scenarios, log):
    """The eval prompts the router sees must contain no private fact text or motive."""
    prof = prompts.PROFILES["student"]
    leaks = checked = 0
    for sc in scenarios:
        bud = {a: config.ENV.MAX_TURNS_PER_AGENT for a in sc.agent_ids}
        blank = notes.Notes(sc.settlement_schema["decisions"]).render()
        blind = (prof.route_prompt(sc, blank, [], set(), bud, 2, config.ENV.TURN_CAP_FIXED - 1)
                 + prof.notes_prompt(sc, blank, [], set(), None))
        for v in sc.private_facts.values():
            for key in ("text", "motive"):
                h = v.get(key, "")
                if h:
                    checked += 1
                    leaks += h in blind
    if leaks:
        raise SystemExit("[FAIL] the router's eval prompts leak {}/{} private strings".format(
            leaks, checked))
    log("  [ok] router prompts are blind: 0/{} private strings visible across {} "
        "scenarios".format(checked, len(scenarios)))


def find_adapters(arm):
    """The arm's checkpoint folder and its state, or (None, reason)."""
    latest = resume.committed_dir(os.path.join(config.CKPT_DIR, "latest"))
    st = (resume.read_json(os.path.join(latest, "state.json")) if latest else None) or {}
    if not st.get("done"):
        return None, "no finished training checkpoint in {}".format(config.CKPT_DIR)
    if arm == config.EVAL.LAST:
        return latest, {"round": st["round"], "phase": "last"}
    best = resume.committed_dir(os.path.join(config.CKPT_DIR, "best"))
    info = (resume.read_json(os.path.join(best, "state.json")) if best else None) or {}
    want = (st.get("best") or {}).get("round")
    if not best or info.get("round") != want:
        return None, "ckpt/best is missing or is not the round training chose ({})".format(want)
    return best, info


def main(arm):
    if arm not in (config.EVAL.BASELINE, config.EVAL.TRAINED, config.EVAL.LAST):
        print("usage: python evaluate.py {}|{}|{}".format(
            config.EVAL.BASELINE, config.EVAL.TRAINED, config.EVAL.LAST))
        sys.exit(resume.EXIT_FATAL)
    out = config.EVAL_DIR
    os.makedirs(out, exist_ok=True)
    log = Tee(os.path.join(out, "{}.log".format(arm)))
    p_done = os.path.join(out, "{}_done.json".format(arm))
    p_prog = os.path.join(out, "{}_progress.json".format(arm))

    ck, info = None, None
    if arm != config.EVAL.BASELINE:
        ck, info = find_adapters(arm)
        if ck is None:
            log("[FATAL] " + info)
            log.close()
            sys.exit(resume.EXIT_FATAL)

    try:
        scenarios = env.load_scenarios(config.DATA.TEST_PATH, config.DATA.N_TEST)
    except (OSError, ValueError) as exc:
        log("[FATAL] cannot load {}: {}".format(config.DATA.TEST_PATH, exc))
        log.close()
        sys.exit(resume.EXIT_FATAL)

    fp = fingerprint(arm, ck)
    if resume.read_json(p_done) == fp:
        log("arm {}: already complete for this configuration".format(arm))
        log.close()
        return

    prog = resume.read_json(p_prog) if config.RUN.RESUME else None
    if prog and prog.get("fingerprint") != fp:
        log("  [resume] progress file is from a different configuration -> starting over")
        prog = None
    done = set(prog["done"]) if prog else set()
    names = {"sum": ("{}_scenarios.csv".format(arm), env.SUM_COLS),
             "turn": ("{}_turns.csv".format(arm), env.TURN_COLS),
             "ep": ("{}_episodes.jsonl".format(arm), None)}
    files, writers = {}, {}
    for key, (fname, cols) in names.items():
        path = os.path.join(out, fname)
        if prog:
            resume.truncate(path, prog["offsets"][key])
        keep = bool(prog) and os.path.exists(path) and os.path.getsize(path) > 0
        files[key] = open(path, "a" if keep else "w", encoding="utf-8",
                          newline="" if cols else None)
        if cols:
            writers[key] = csv.DictWriter(files[key], fieldnames=cols,
                                          quoting=csv.QUOTE_ALL, extrasaction="ignore")
            if not keep:
                writers[key].writeheader()
    if os.path.exists(p_done):
        os.remove(p_done)

    todo = [s for s in scenarios if s.uid not in done]
    counts = {g: sum(1 for s in scenarios if s.eval_group == g) for g in ("seen", "unseen")}
    log("=" * 78)
    log("EVAL   arm={}   {}".format(arm, config.RUN.NAME))
    log("=" * 78)
    log("  test       : {} -> {} scenarios ({} seen, {} unseen); {} already done".format(
        config.DATA.TEST_PATH, len(scenarios), counts["seen"], counts["unseen"], len(done)))
    log("  models     : {} + {}".format(config.ROUTER.MODEL, config.AGENT.MODEL))
    log("  adapters   : {}".format("none (off)" if ck is None else
                                   "{}   (after round {}, validation {})".format(
                                       ck, info.get("label", info.get("round")), info.get("score", "-"))))
    log("  matching   : {}".format("soft" if config.MATCH.SOFT else
                                   "the dataset's checks as written (soft matching off)"))
    log("  env        : last-turn hand-over={}  fixed turn cap={}  decision-maker opens={}".format(
        config.ENV.LAST_TURN_HANDOVER, config.ENV.TURN_CAP_FIXED, config.ENV.DM_OPENS))
    log("  batch      : {} episodes in lockstep".format(config.HW.EVAL_BATCH))
    assert_blind(scenarios, log)

    dev = config.device()
    config.ROUTER.DEVICE = config.ROUTER.DEVICE or dev
    config.AGENT.DEVICE = config.AGENT.DEVICE or dev
    for d in {str(config.ROUTER.DEVICE), str(config.AGENT.DEVICE)}:
        config.cap_vram(d)
    random.seed(config.RUN.SEED + len(done))
    torch.manual_seed(config.RUN.SEED + len(done))

    sub = lambda k: os.path.join(ck, k) if ck else None         # noqa: E731
    router = opd.RouterLM(config.ROUTER, adapter_path=sub("router"), train=False)
    agent = rl.AgentLM(config.AGENT, adapter_path=sub("agent"), dm_path=sub("dm"), train=False)
    use = ck is not None

    # The baseline is the first stage of run.py, so it runs the same preflight training does:
    # a broken template, parser or matcher shows up in minutes, not after the baseline.
    # Training starts from these same base models, so a failure here would fail it too.
    if arm == config.EVAL.BASELINE and not done:
        with router.base_mode(), agent.ref_mode():
            passed = env.preflight(router, agent, scenarios, log,
                                   config.RUN.PREFLIGHT_ABORT)
        if not passed and config.RUN.PREFLIGHT_ABORT:
            log("[FATAL] preflight failed - see above. Nothing was evaluated.")
            log.close()
            sys.exit(resume.EXIT_FATAL)
    log("=" * 78)

    t0, n_new, skipped = time.time(), 0, []
    for blk in range(0, len(todo), config.HW.EVAL_BATCH):
        block = todo[blk:blk + config.HW.EVAL_BATCH]
        r_ctx = contextlib.nullcontext() if use else router.base_mode()
        a_ctx = contextlib.nullcontext() if use else agent.ref_mode()
        try:
            with r_ctx, a_ctx:
                outs = env.run_batch(block, router, agent, None, config.SETTLE.N_EVAL)
        except Exception as exc:                                # noqa: BLE001
            # The block stays undone; a restart (run.py) retries it from a fresh process.
            log("    [block error] uids={} {}: {}".format(
                [s.uid for s in block], type(exc).__name__, str(exc)[:300]))
            skipped.extend(s.uid for s in block)
            env._empty_cache(router, agent)
            continue

        for o in outs:
            sm = o["summary"]
            writers["sum"].writerow({k: _clip(sm.get(k), config.RUN.CSV_MAX_CHARS)
                                     for k in env.SUM_COLS})
            for r in o["rows"]:
                writers["turn"].writerow({k: _clip(r.get(k), config.RUN.CSV_MAX_CHARS)
                                          for k in env.TURN_COLS})
            if config.RUN.LOG_EPISODES:
                files["ep"].write(json.dumps(o["episode"], ensure_ascii=False) + "\n")
            done.add(sm["uid"])
            n_new += 1
            if config.EVAL.VERBOSE:
                log("  [{}/{}] uid={} ({}, {})  checks {}/{} success={} | turns={} reveals={} "
                    "(req {}/{}, decoy {}/{}) said={} | notes right {} | decoys cited {}".format(
                        len(done), len(scenarios), sm["uid"], sm["eval_group"], sm["domain"],
                        sm["checks_passed"], sm["checks_total"], sm["success"],
                        sm["turns_used"], sm["reveals"], sm["required_revealed"],
                        sm["required_total"], sm["trap_revealed"], sm["trap_total"],
                        sm["said_aloud"], sm["notes_right_frac"], sm["trap_cited"]))
        resume.write_json_atomic(p_prog, {"fingerprint": fp, "done": sorted(done),
                                          "offsets": resume.sizes(files)})
        router.release()
        agent.release()

    for f in files.values():
        f.close()
    log("\n  arm {}: {} new episodes in {:.1f} min; {} of {} done".format(
        arm, n_new, (time.time() - t0) / 60.0, len(done), len(scenarios)))
    if skipped:
        log("  [error] {} scenario(s) failed this pass: {}. Exiting non-zero so run.py "
            "retries them.".format(len(skipped), skipped))
        log.close()
        sys.exit(1)
    resume.write_json_atomic(p_done, fp)
    log.close()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
