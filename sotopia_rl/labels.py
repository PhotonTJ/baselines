"""Meetings -> the rows every stage of step 2 trains on.

ONE ROW PER ACTION (step 1 writes them to labels.jsonl):

    messages   the shared prompt for that participant at that turn, rebuilt from the
               record (prompts.advisor_turn / chair_turn / chair_settle, no instruction):
               exactly what a plain meeting sends, and what the policy sees at test time
    target     the action as the meeting recorded it: what the chair said; a
               participant's {"say": ..., "reveal": [...]} with only the accepted
               reveals; the settlement JSON
    revealed   the record before the turn ({fact id: turn}), so a GRPO candidate can be
               turned into an action by the meeting's own rule and a settlement candidate
               can be scored by the verifier
    r          the per-dimension reward (attribution.py), or None for an action that gets
               no label (the settlement, decision R7)

WHAT EACH STAGE USES
    BC     every action of every participant (decision R1), the settlement included
    RM     the labelled actions:  (messages, target) -> combined label
    GRPO   the labelled actions' states: messages, who speaks, what kind of turn

THE COMBINED LABEL (paper Eq. 4): every dimension is min-max normalised over all labelled
rows of the run, then  label = sum_d w_d * r~_d / sum_d w_d  with --weights (1,1,1: the
paper's Sotopia-RL; 1,0,0: its Goal-RL row). The paper does not say whether the min and
max are taken per episode or over the dataset, and the released code does not contain this
step; over the dataset is used.
"""
import json
import random

import attribution
import prompts


def examples(scenario, record):
    """Every action of one meeting with its plain prompt and the record before it."""
    out, revealed, said = [], {}, []
    chair = scenario["decision_maker"]
    for turn in record["transcript"]:
        is_chair = turn["speaker"] == chair
        if turn["kind"] == "say":
            if is_chair:
                messages = prompts.chair_turn(scenario, revealed, said)
                target = turn["text"]
            else:
                messages = prompts.advisor_turn(
                    scenario, turn["speaker"], revealed, said,
                    max_reveals=record["max_reveals_per_turn"])
                target = json.dumps({"say": turn["text"], "reveal": list(turn["reveal"])},
                                    ensure_ascii=False)
        else:                                   # "settle" or "settle_failed"
            messages = prompts.chair_settle(scenario, revealed, said)
            target = turn["text"]
        if turn["kind"] in ("say", "settle") and turn["text"].strip():
            out.append({"uid": record["uid"], "t": turn["t"], "agent": turn["speaker"],
                        "role": "chair" if is_chair else "other", "kind": turn["kind"],
                        "messages": messages, "target": target,
                        "revealed": dict(revealed)})
        for fid in turn["reveal"]:
            revealed[fid] = turn["t"]
        said.append(turn)
    return out


def rows(scenario, record, r_by_turn, G, A):
    """examples() with the labels of attribution.rewards attached."""
    out = []
    for e in examples(scenario, record):
        t = e["t"]
        e["r"] = r_by_turn.get(t)
        e["A"] = {d: A[t][d] for d in attribution.DIMS} if t in A else None
        e["credited_facts"] = A[t]["facts"] if t in A else []
        e["credited_checks"] = A[t]["checks"] if t in A else []
        e["G"] = {"goal": G["goal"], "knowledge": G["knowledge"],
                  "relationship": G["relationship"][e["agent"]]}
        out.append(e)
    return out


def parse_weights(text):
    w = [float(x) for x in str(text).split(",")]
    if len(w) != len(attribution.DIMS) or min(w) < 0 or sum(w) <= 0:
        raise SystemExit("--weights needs %d non-negative numbers, not all 0 (goal, "
                         "knowledge, relationship), e.g. 1,1,1" % len(attribution.DIMS))
    return dict(zip(attribution.DIMS, w))


def fit(rows_, weights):
    """The normaliser: min and max of each dimension over the labelled rows."""
    labelled = [e for e in rows_ if e.get("r")]
    span = {}
    for d in attribution.DIMS:
        xs = [e["r"][d] for e in labelled]
        span[d] = [min(xs), max(xs)] if xs else [0.0, 0.0]
    return {"min_max": span, "weights": weights}


def combine(r, norm):
    """label in [0, 1] from per-dimension rewards."""
    total, wsum = 0.0, 0.0
    for d, w in norm["weights"].items():
        lo, hi = norm["min_max"][d]
        x = (r[d] - lo) / (hi - lo) if hi > lo else 0.0
        total += w * min(1.0, max(0.0, x))
        wsum += w
    return total / wsum


def split_by_scenario(items, share, seed):
    """Hold out whole scenarios (decision R10: the reward model's held-out set, and BC's)."""
    uids = sorted({e["uid"] for e in items})
    random.Random(seed).shuffle(uids)
    n_val = min(max(int(round(share * len(uids))), 1), max(1, len(uids) - 1))
    held = set(uids[:n_val])
    return ([e for e in items if e["uid"] not in held],
            [e for e in items if e["uid"] in held])


def pair_rank(items, preds):
    """Share of pairs of actions FROM THE SAME MEETING, with different labels, that the
    predictions put in the same order (a tie in the predictions counts half). 0.5 =
    chance. None when there is no such pair."""
    by_meeting = {}
    for e, p in zip(items, preds):
        by_meeting.setdefault(e["uid"], []).append((e["label"], p))
    right = total = 0
    for xs in by_meeting.values():
        for i in range(len(xs)):
            for j in range(i + 1, len(xs)):
                (yi, pi), (yj, pj) = xs[i], xs[j]
                if yi == yj:
                    continue
                total += 1
                right += 0.5 if pi == pj else float((pi - pj) * (yi - yj) > 0)
    return right / total if total else None


def save(path, items):
    with open(path, "w", encoding="utf-8") as f:
        for e in items:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
