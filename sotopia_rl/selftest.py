"""Checks the data, the meeting rules and everything Sotopia-RL adds, with a scripted model.

    python selftest.py

A few minutes, no GPU, no model download, no network. Run it once after copying the folder
and after any change to the code. It must end with "N of N checks passed".

What it cannot check: the PyTorch code of step 2 (student.py). `python smoke_test.py` on
the training machine does that.

The last check compares this folder with the shared `common/` package the other baselines
use (split, scores, every participant's prompt, a scripted meeting turn for turn). It is
skipped, with a note, when `common/` is not next to this folder.
"""
import collections
import json
import os
import sys

import attribution
import config
import data
import episode
import labels
import meeting
import oracle
import prompts
import rl_prompts
import runlog
import step2_train
import verifier
from mock_llm import MockChat

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print("%s  %s%s" % ("PASS" if ok else "FAIL", name, ("  - " + detail) if detail else ""),
          flush=True)


class Recorder:
    def __init__(self, inner):
        self.inner, self.calls = inner, []

    def chat(self, messages, **kw):
        out = self.inner.chat(messages, **kw)
        self.calls.append({"messages": messages, "replies": out})
        return out


def hidden_material(s, agent_id, revealed, text):
    """Anything in `text` that `agent_id` must not see (None: someone who may see only
    what is public)."""
    out = []
    visible = {fact["text"] for fid, fact in s["private_facts"].items()
               if fact["owner"] == agent_id or fid in revealed}
    for fid, fact in s["private_facts"].items():
        mine = agent_id is not None and fact["owner"] == agent_id
        if not mine and fid not in revealed and fact["text"] in text:
            out.append("unrevealed %s" % fid)
        if fact["trigger"] in text or fact["motive"] in text:
            out.append("trigger/motive of %s" % fid)
    secret = list(s["content_checks"].values()) + list(s["provenance_checks"].values()) \
        + list(s["acceptance_conditions"]) + [d["why"] for d in s["decisive_facts"]] \
        + [x["c_f_reason"] for x in s["private_facts"].values()]
    if any(x and x in text and not any(x in seen for seen in visible) for x in secret):
        out.append("part of the answer key")
    return out


def hand_built(s):
    """A finished meeting written by hand: the chair asks; the owner of the first needed
    fact reveals it; someone reveals a distractor; the chair asks again; each remaining
    needed fact is revealed by its owner, one turn each; the chair settles with the
    oracle's answer. -> (record, expected A per turn) or None."""
    needed = sorted(meeting.required_reveals(s))
    chair = s["decision_maker"]
    roles = meeting.fact_roles(s)
    distractors = [f for f, r in roles.items() if r == "distractor"
                   and s["private_facts"][f]["owner"] != chair]
    if len(needed) < 2 or not distractors or \
            any(s["private_facts"][f]["owner"] == chair for f in needed):
        return None
    gold, _, _ = oracle.solve(s)
    tr, revealed = [], {}

    def add(speaker, kind, reveal=()):
        t = len(tr) + 1
        tr.append({"t": t, "speaker": speaker, "kind": kind, "text": "x",
                   "reveal": list(reveal), "is_chair": speaker == chair})
        for f in reveal:
            revealed[f] = t
        return t

    asked1 = add(chair, "say")
    by = {needed[0]: add(s["private_facts"][needed[0]]["owner"], "say", [needed[0]])}
    dist_t = add(s["private_facts"][distractors[0]]["owner"], "say", [distractors[0]])
    asked2 = add(chair, "say")
    for f in needed[1:]:
        by[f] = add(s["private_facts"][f]["owner"], "say", [f])
    settle_t = add(chair, "settle")
    res = verifier.score(s, gold, set(revealed))
    record = {"uid": s["uid"], "transcript": tr, "revealed": revealed,
              "content_results": res["content_results"],
              "provenance_results": res["provenance_results"],
              "summary": {"checks_frac": res["checks_frac"]}}
    passed = [c for c, ok in list(res["content_results"].items())
              + list(res["provenance_results"].items()) if ok]
    flips = collections.defaultdict(set)
    for d in s["decisive_facts"]:
        for c in d["flips"]:
            flips[c].add(d["fact_id"])

    def goal(facts):
        return len([c for c in passed if flips[c] & set(facts)]) / len(passed)

    n = len(needed)
    exp = {asked1: {"knowledge": 1 / n, "goal": goal([needed[0]])},
           asked2: {"knowledge": (n - 1) / n, "goal": goal(needed[1:])},
           dist_t: {"knowledge": 0.0, "goal": 0.0}}
    for f, t in by.items():
        exp[t] = {"knowledge": 1 / n, "goal": goal([f])}
    return record, exp, settle_t, passed


def main():
    rows = data.load_all()
    ids = data.split_ids()
    by_uid = {s["uid"]: s for s in rows}
    train = data.load("train")
    args = config.defaults()
    mcfg = config.meeting_config(args)

    # ------------------------------------------------------------ data and split
    check("1100 scenarios, 100 per domain",
          len(rows) == 1100 and set(collections.Counter(
              s["domain"] for s in rows).values()) == {100})
    sizes = {k: len(v) for k, v in ids.items()}
    check("split is train 720 / valid 45 / test_seen 135 / test_unseen 200", sizes == {
        "train": 720, "valid": 45, "test_seen": 135, "test_unseen": 200}, str(sizes))
    sha = runlog._file_sha(data.SPLIT_FILE)
    check("data/split.json is the split the other baselines use (sha256)",
          sha == data.SPLIT_SHA256, "found %s" % sha)
    chair_needed = sum(1 for s in train for f in meeting.required_reveals(s)
                       if s["private_facts"][f]["owner"] == s["decision_maker"])
    check("no needed fact belongs to the chair (the chair cannot reveal, so every needed "
          "fact on the record was revealed by a participant after a chair turn)",
          chair_needed == 0, "%d" % chair_needed)

    # ------------------------------------------------------------ defaults
    want = dict(llm="Qwen/Qwen3-8B", seed=1, who="all", student_temperature=0.0,
                episode_llm="", episodes_per_scenario=1, judge_llm="", judge_temperature=0.0,
                attribution="computed", label_settlement=False, settle_reward="verifier",
                weights="1,1,1", lora_r=8, lora_alpha=16, lora_dropout=0.05, cutoff_len=4096,
                bc_lr=1e-4, bc_batch_size=2, bc_epochs=3, bc_steps=0, rm_lr=4e-5,
                rm_batch_size=1, rm_steps=8000, rm_warmup_ratio=0.1, rm_scheduler="linear",
                rm_gate=0.0, grpo_lr=5e-6, grpo_batch_states=4, num_generations=16,
                grpo_epochs=2, beta=0.04, grpo_temperature=1.0, grpo_scheduler="linear",
                temperature=0.8, top_p=0.95, top_k=20, val_size=0.1)
    wrong = {k: (getattr(args, k), v) for k, v in want.items() if getattr(args, k) != v}
    check("the defaults are the chosen ones: the alternative column for R1, R2, R3, R6, R7, "
          "R8, R9, R14; the plan's default for R4, R5, R10, R11, R12, R13, R15",
          not wrong, str(wrong))

    # ------------------------------------------------------------ episodes
    played = []
    sent_ok, parse_bad, canon_bad, calls_bad = [], [], [], []
    for s in train:
        rec = Recorder(MockChat(seed=len(played) + 1))
        r = episode.play(s, rec, mcfg)
        played.append((s, r))
        spoken = [t for t in r["transcript"]]
        if len(rec.calls) != len(spoken):
            calls_bad.append(s["uid"])
            continue
        ex = {e["t"]: e for e in labels.examples(s, r)}
        revealed = {}
        for call, turn in zip(rec.calls, spoken):
            e = ex.get(turn["t"])
            if e is not None and e["messages"] != call["messages"]:
                sent_ok.append("%s t%d" % (s["uid"], turn["t"]))
            if turn["kind"] == "say" and not turn["is_chair"]:
                say, acc, _ = meeting.parse_advisor_reply(s, turn["speaker"], revealed,
                                                          turn["raw"], mcfg.max_reveals_per_turn)
                if (say, acc) != (turn["text"], turn["reveal"]):
                    parse_bad.append("%s t%d" % (s["uid"], turn["t"]))
            if e is not None and turn["kind"] in ("say", "settle"):
                act, _ = step2_train.canonical(e, turn["raw"], by_uid, mcfg.max_reveals_per_turn)
                if act != e["target"]:
                    canon_bad.append("%s t%d" % (s["uid"], turn["t"]))
            for f in turn["reveal"]:
                revealed[f] = turn["t"]
    check("a plain meeting makes one call per turn and nothing else (720 train scenarios)",
          not calls_bad, str(calls_bad[:3]))
    check("every training row's prompt is exactly the prompt the meeting sent at that turn",
          not sent_ok, str(sent_ok[:3]))
    check("parse_advisor_reply, factored out of the meeting, gives what the meeting "
          "recorded for every participant reply", not parse_bad, str(parse_bad[:3]))
    check("a GRPO candidate is turned into an action exactly as the meeting does: the "
          "recorded reply of every action gives back its training target",
          not canon_bad, str(canon_bad[:3]))

    # ------------------------------------------------------------ attribution
    bad, n_built = [], 0
    for s in train:
        built = hand_built(s)
        if built is None:
            continue
        n_built += 1
        record, exp, settle_t, passed = built
        A = attribution.computed(s, record)
        if set(A) != set(exp):
            bad.append("%s: labelled turns %s" % (s["uid"], sorted(A)))
            continue
        for t, e in exp.items():
            if abs(A[t]["knowledge"] - e["knowledge"]) > 1e-9 or \
                    abs(A[t]["goal"] - e["goal"]) > 1e-9 or A[t]["relationship"] != 1.0:
                bad.append("%s t%d: %s vs %s" % (s["uid"], t, A[t], e))
        A2 = attribution.computed(s, record, label_settlement=True)
        if A2.get(settle_t, {}).get("goal") != 1.0 or A2[settle_t]["knowledge"] != 0.0:
            bad.append("%s: settlement label" % s["uid"])
    check("computed attribution on %d hand-built meetings: a chair turn is credited with "
          "the needed facts revealed after it (until its next turn), a participant with "
          "the facts it revealed, a distractor with nothing; goal credit = the passing "
          "checks those facts flip; every action gets the relationship score; the "
          "settlement is unlabelled unless --label_settlement" % n_built,
          not bad and n_built > 300, "; ".join(bad[:3]))

    bad = []
    for s, r in played:
        rel = {a["agent_id"]: i - 2 for i, a in enumerate(s["agents"])}
        G = attribution.episode_scores(s, r, rel)
        A = attribution.computed(s, r)
        R = attribution.rewards(s, r, G, A)
        needed_on = len(meeting.required_reveals(s) & set(r["revealed"]))
        ka = sum(a["knowledge"] for a in A.values())
        if abs(ka - (2.0 if needed_on else 0.0)) > 1e-9:
            bad.append("%s: knowledge credit sums to %.3f" % (s["uid"], ka))
        kr = sum(x["knowledge"] for x in R.values())
        if needed_on and abs(kr - 2 * G["knowledge"]) > 1e-9:
            bad.append("%s: knowledge reward sums to %.3f" % (s["uid"], kr))
        if any(not 0 <= a["goal"] <= 1 for a in A.values()):
            bad.append("%s: goal credit outside [0, 1]" % s["uid"])
        speaker = {t["t"]: t["speaker"] for t in r["transcript"]}
        if any(R[t]["relationship"] != rel[speaker[t]] for t in R):
            bad.append("%s: relationship reward" % s["uid"])
        if set(A) != {t["t"] for t in r["transcript"] if t["kind"] == "say"}:
            bad.append("%s: labelled turns" % s["uid"])
    check("on 720 scripted episodes: every needed fact on the record is credited to "
          "exactly two actions (so the knowledge rewards sum to 2 x G), goal credit is in "
          "[0, 1], each action's relationship reward is its speaker's score, and exactly "
          "the spoken turns are labelled", not bad, "; ".join(bad[:3]))

    # ------------------------------------------------------------ the judge, the attributor
    leaks = []
    for s, r in played[:200]:
        rev = set(r["revealed"])
        text = rl_prompts.judge(s, r)[1]["content"]
        leaks += ["%s judge: %s" % (s["uid"], x) for x in hidden_material(s, None, rev, text)]
        for a in s["agents"]:
            for d in attribution.DIMS:
                msgs, keys, turns = rl_prompts.attribution(s, r, a["agent_id"], d)
                leaks += ["%s attribution %s: %s" % (s["uid"], a["agent_id"], x)
                          for x in hidden_material(s, a["agent_id"], rev, msgs[1]["content"])]
    check("the judge's and the attributor's prompts show no trigger, motive, unrevealed "
          "fact of anyone else, or part of the answer key (200 episodes, every "
          "participant and dimension)", not leaks, "; ".join(leaks[:3]))

    s, r = played[0]
    ids_ = [a["agent_id"] for a in s["agents"]]

    class Fixed:
        def __init__(self, reply):
            self.reply = reply

        def chat(self, messages, **kw):
            return [self.reply]

    cases = [
        (json.dumps({i: {"reasoning": "r", "score": 2} for i in ids_}), {i: 2.0 for i in ids_}, []),
        (json.dumps({i: 3 for i in ids_}), {i: 3.0 for i in ids_}, []),
        (json.dumps({i: {"score": 9} for i in ids_}), {i: 0.0 for i in ids_}, ids_),
        ("they were nice", {i: 0.0 for i in ids_}, ids_),
        ("```json\n" + json.dumps({ids_[0]: {"score": -4}}) + "\n```",
         dict({i: 0.0 for i in ids_}, **{ids_[0]: -4.0}), ids_[1:]),
    ]
    ok = all(attribution.judge_relationship(s, r, Fixed(rep))[0::2] == (sc, miss)
             for rep, sc, miss in cases)
    keys = ["Turn 1 by X", "Turn 3 by X", "Turn 5 by X"]
    p = attribution.parse_scores(json.dumps({"Turn 1 by X": 3, "Turn 3 by X": "2",
                                             "Turn 5 by X": 7}), keys)
    ok2 = p == {"Turn 1 by X": 3.0, "Turn 3 by X": 2.0, "Turn 5 by X": None} and \
        attribution.parse_scores("nothing", keys) == {k: None for k in keys}
    A, calls = attribution.by_llm(s, r, MockChat(seed=2), attribution.DIMS)
    talkers = {t["speaker"] for t in r["transcript"] if t["kind"] == "say"}
    ok3 = set(A) == {t["t"] for t in r["transcript"] if t["kind"] == "say"} and \
        all(0 <= A[t][d] <= 1 for t in A for d in attribution.DIMS) and \
        len(calls) == 3 * len(talkers)
    check("a judge reply is read nested or flat, fenced or not; out of range, missing or "
          "unreadable -> 0 and counted; attribution scores outside 0-3 are dropped; "
          "--attribution llm makes one call per participant and dimension and gives every "
          "spoken action a value in [0, 1]", ok and ok2 and ok3, "%s %s %s" % (ok, ok2, ok3))

    # ------------------------------------------------------------ labels
    items = [{"uid": "a", "r": {"goal": 0.2, "knowledge": 0.0, "relationship": -2}},
             {"uid": "a", "r": {"goal": 0.6, "knowledge": 0.5, "relationship": 3}},
             {"uid": "b", "r": {"goal": 0.4, "knowledge": 1.0, "relationship": 3}},
             {"uid": "b", "r": None}]
    n111 = labels.fit(items, labels.parse_weights("1,1,1"))
    n100 = labels.fit(items, labels.parse_weights("1,0,0"))
    l111 = [labels.combine(e["r"], n111) for e in items[:3]]
    l100 = [labels.combine(e["r"], n100) for e in items[:3]]
    want111 = [(0 + 0 + 0) / 3, (1 + 0.5 + 1) / 3, (0.5 + 1 + 1) / 3]
    flat = labels.fit([{"uid": "a", "r": {"goal": 0.3, "knowledge": 0.3, "relationship": 1}}],
                      labels.parse_weights("1,1,1"))
    ok = all(abs(x - y) < 1e-9 for x, y in zip(l111, want111)) and \
        all(abs(x - y) < 1e-9 for x, y in zip(l100, [0.0, 1.0, 0.5])) and \
        labels.combine({"goal": 0.3, "knowledge": 0.3, "relationship": 1}, flat) == 0.0
    check("the combined label: each dimension min-max normalised over the labelled rows, "
          "then the weighted mean (1,1,1 Sotopia-RL; 1,0,0 Goal-RL); an unlabelled row is "
          "ignored; a dimension that never varies contributes 0", ok, str(l111))

    it = [{"uid": "a", "label": 0.1}, {"uid": "a", "label": 0.5}, {"uid": "a", "label": 0.9},
          {"uid": "b", "label": 0.0}]
    ok = labels.pair_rank(it, [1, 2, 3, 99]) == 1.0 and labels.pair_rank(it, [3, 2, 1, -9]) \
        == 0.0 and labels.pair_rank(it, [5, 5, 5, 5]) == 0.5 and \
        labels.pair_rank([{"uid": "a", "label": 1}, {"uid": "b", "label": 0}], [0, 1]) is None
    tr_, va_ = labels.split_by_scenario(
        [{"uid": s["uid"]} for s in train for _ in range(3)], 0.1, 1)
    ok2 = not ({e["uid"] for e in tr_} & {e["uid"] for e in va_}) and \
        len({e["uid"] for e in va_}) == 72
    check("pair-ranking counts only pairs from one meeting (ties in the prediction count "
          "half); the held-out set is whole scenarios (72 of 720)", ok and ok2)

    bad = []
    for s, r in played:
        if r["settlement"] is None:
            continue
        e = [x for x in labels.examples(s, r) if x["kind"] == "settle"][0]
        act, info = step2_train.canonical(e, json.dumps(r["settlement"]), by_uid, 0)
        sc = step2_train.score_candidates(None, e, [act], [info], by_uid,
                                          config.defaults())[0]
        if abs(sc - r["summary"]["checks_frac"]) > 1e-9:
            bad.append(s["uid"])
    check("with --label_settlement --settle_reward verifier a settlement candidate scores "
          "exactly what the meeting's own settlement scored", not bad, str(bad[:3]))

    # ------------------------------------------------------------ parity with common/
    parent = os.path.dirname(config.HERE)
    if not os.path.isdir(os.path.join(parent, "common")):
        print("SKIP  comparison with the shared common/ package (not present next to "
              "this folder)")
    else:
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
        check("same as the shared common/ package on all 1100 scenarios: split, scores, "
              "every participant's prompt, and a scripted meeting turn for turn",
              not diff, "; ".join(diff[:3]))

    print("%d of %d checks passed" % (sum(RESULTS), len(RESULTS)))
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
