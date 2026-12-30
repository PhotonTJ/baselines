"""From a finished meeting to a reward for every action, per dimension.

THE PAPER (Eq. 3, "direct attribution"):   r_t,d = G_d * A_d(a_t, tau)

    G_d   the episode's score on dimension d (in SOTOPIA: an LLM judge, per agent)
    A_d   how much action t mattered for d, in [0, 1], judged with the WHOLE finished
          episode in view ("offline"). The released code asks for 0-3 and divides by 3.

EPISODE SCORES G (decision R5: three dimensions)

    goal          the share of the scenario's checks the settlement passes (the verifier);
                  the same for every participant - the meeting has one goal
    knowledge     the share of the facts the decision needs that reached the record
                  (meeting.required_reveals); the same for every participant
    relationship  the judge's -5..5 for that participant (rl_prompts.judge; one call per
                  meeting). Unreadable -> 0 and counted.

ATTRIBUTION A (decision R6, chosen: `--attribution computed`; the paper's LLM attribution
is `--attribution llm`)

    computed. Every needed fact on the record is CREDITED to two actions: the turn that put
    it on the record, and the chair's last spoken turn before that (the request it
    answered; the chair always opens, so there is one). Then, for an action t:

        A_knowledge(t)    = needed facts credited to t / needed facts on the record
        A_goal(t)         = passing checks that a fact credited to t flips (the scenario's
                            decisive_facts) / passing checks
        A_relationship(t) = 1      (no rule can place a relationship in one turn: every
                                    action of the participant gets its G - the paper's
                                    "uniform" attribution, for this dimension only)

        so  r_knowledge(t) = facts t brought or asked for / facts needed
            r_goal(t)      = checks t's facts made pass / checks
        A distractor, a fact nobody needed, or a reveal no check depends on earns nothing.

    llm. The attributor (rl_prompts.attribution) reads the finished meeting and scores
    each action of one participant 0-3 for one dimension; A = score / 3. One call per
    participant and dimension. A score it does not give is 0 and counted.

THE SETTLEMENT (decision R7, chosen: no label). The settlement is cloned in BC but gets no
reward and is not a GRPO state. `--label_settlement` labels it: A_goal = 1 (the settlement
is what the checks read), A_knowledge = 0, A_relationship = 1.

The answer key (checks, decisive facts, needed facts) is used here, on TRAIN meetings, to
score what happened - as the paper's judge scores its episodes. It never reaches a prompt.
"""
import json

import meeting
import rl_prompts

DIMS = ("goal", "knowledge", "relationship")


def actions(record, label_settlement=False):
    """The turns that get a reward."""
    kinds = ("say", "settle") if label_settlement else ("say",)
    return [t for t in record["transcript"] if t["kind"] in kinds]


def credit(scenario, record):
    """needed fact on the record -> {"revealed_at": t, "asked_at": t of the chair's last
    spoken turn before it}."""
    needed = meeting.required_reveals(scenario)
    chair = scenario["decision_maker"]
    chair_says = [t["t"] for t in record["transcript"]
                  if t["speaker"] == chair and t["kind"] == "say"]
    out = {}
    for fid, at in record["revealed"].items():
        if fid not in needed:
            continue
        asked = [c for c in chair_says if c < at]
        out[fid] = {"revealed_at": at, "asked_at": asked[-1] if asked else None}
    return out


def episode_scores(scenario, record, relationship):
    """G per dimension. relationship: {agent id: -5..5} (from the judge)."""
    needed = meeting.required_reveals(scenario)
    s = record["summary"]
    return {"goal": s["checks_frac"],
            "knowledge": len(needed & set(record["revealed"])) / len(needed) if needed else 0.0,
            "relationship": {a["agent_id"]: float(relationship.get(a["agent_id"], 0))
                             for a in scenario["agents"]}}


def passing_checks(record):
    return [c for c, ok in list(record["content_results"].items())
            + list(record["provenance_results"].items()) if ok]


def computed(scenario, record, label_settlement=False):
    """A per action: {t: {"goal": a, "knowledge": a, "relationship": a, "facts": [...],
    "checks": [...]}}."""
    cred = credit(scenario, record)
    flips = {}
    for d in scenario["decisive_facts"]:
        for c in d["flips"]:
            flips.setdefault(c, set()).add(d["fact_id"])
    passed = passing_checks(record)
    out = {}
    for turn in actions(record, label_settlement):
        t = turn["t"]
        if turn["kind"] == "settle":
            out[t] = {"goal": 1.0, "knowledge": 0.0, "relationship": 1.0, "facts": [],
                      "checks": passed}
            continue
        mine = sorted(f for f, c in cred.items() if t in (c["revealed_at"], c["asked_at"]))
        checks = sorted(c for c in passed if flips.get(c, set()) & set(mine))
        out[t] = {"goal": len(checks) / len(passed) if passed else 0.0,
                  "knowledge": len(mine) / len(cred) if cred else 0.0,
                  "relationship": 1.0, "facts": mine, "checks": checks}
    return out


def parse_scores(reply, keys, top=3):
    """{key: score 0..top} from an attributor reply; missing or unreadable keys -> None."""
    obj = meeting.extract_json(reply or "")
    out = {}
    for k in keys:
        v = obj.get(k) if isinstance(obj, dict) else None
        try:
            v = float(v)
        except (TypeError, ValueError):
            v = None
        out[k] = None if v is None or not 0 <= v <= top else v
    return out


def by_llm(scenario, record, llm, dims, max_tokens=512, temperature=0.0,
           label_settlement=False):
    """The paper's attribution. -> (A per action as in computed(), the calls made)."""
    wanted = {t["t"] for t in actions(record, label_settlement)}
    out = {t: {"facts": [], "checks": []} for t in wanted}
    calls = []
    for a in scenario["agents"]:
        if not any(t["speaker"] == a["agent_id"] and t["t"] in wanted
                   for t in record["transcript"]):
            continue
        for d in dims:
            messages, keys, turns = rl_prompts.attribution(scenario, record, a["agent_id"], d)
            reply = llm.chat(messages, max_tokens=max_tokens, temperature=temperature,
                             top_p=1.0, top_k=0, n=1)[0]
            scores = parse_scores(reply, keys)
            calls.append({"agent": a["agent_id"], "dimension": d, "reply": reply,
                          "scores": scores,
                          "missing": [k for k, v in scores.items() if v is None]})
            for k, t in zip(keys, turns):
                if t in out:
                    out[t][d] = (scores[k] or 0.0) / 3.0
    for t in out:
        for d in DIMS:
            out[t].setdefault(d, 0.0)
    return out, calls


def judge_relationship(scenario, record, llm, max_tokens=1024, temperature=0.0):
    """-> ({agent id: -5..5}, the reply, [agent ids the judge did not score])."""
    reply = llm.chat(rl_prompts.judge(scenario, record), max_tokens=max_tokens,
                     temperature=temperature, top_p=1.0, top_k=0, n=1)[0]
    obj = meeting.extract_json(reply or "")
    scores, missing = {}, []
    for a in scenario["agents"]:
        v = obj.get(a["agent_id"]) if isinstance(obj, dict) else None
        if isinstance(v, dict):
            v = v.get("score")
        try:
            v = float(v)
        except (TypeError, ValueError):
            v = None
        if v is None or not -5 <= v <= 5:
            missing.append(a["agent_id"])
            v = 0.0
        scores[a["agent_id"]] = v
    return scores, reply, missing


def rewards(scenario, record, G, A):
    """r_t,d = G_d * A_d(t) for every labelled action. -> {t: {dim: r}}"""
    out = {}
    for turn in record["transcript"]:
        t = turn["t"]
        if t not in A:
            continue
        out[t] = {"goal": G["goal"] * A[t]["goal"],
                  "knowledge": G["knowledge"] * A[t]["knowledge"],
                  "relationship": G["relationship"][turn["speaker"]] * A[t]["relationship"]}
    return out


def dumps(x):
    return json.dumps(x, ensure_ascii=False)
