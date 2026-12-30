"""One meeting with (or without) a strategist advising the chair, and running many of them.

At every chair turn - when it speaks AND when it records the decision - the strategist
reads the meeting from the chair's point of view and writes one strategy. The chair's
prompt gets one extra sentence carrying it; the chair may ignore it. Everything else about
the meeting is the shared protocol in meeting.py.

The strategist's side of the meeting is kept as a chat conversation, exactly as the
authors store a trajectory:

    system     the strategist's instructions
    human      the context of the meeting + the turns so far      ("the first strategy is:")
    gpt        Strategy: ...
    human      the turns since                                    ("the next strategy is:")
    gpt        Strategy: ...
    ...

That conversation is saved with the meeting (record["epo"]["messages"]); step 2 judges it
and step 3 trains on it.
"""
import collections
import re

import localmodel
import meeting
import prompts
import runlog

MAX_STRATEGY_WORDS = 40      # a hard stop for a model that writes an essay; the prompt asks
                             # for 10. Longer strategies are cut and counted.


def parse_strategy(raw):
    """The model's reply -> (strategy text without the "Strategy:" tag, followed_format,
    was_cut). An empty strategy means the model gave none."""
    text = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.S).strip()
    m = re.search(r"(?im)^\W*strategy\s*:\s*(.*)$", text) or \
        re.search(r"(?i)strategy\s*:\s*([^\n]*)", text)
    ok = bool(m)
    if m:
        content = m.group(1)
    else:
        content = next((line for line in text.splitlines() if line.strip()), "")
    content = content.strip().strip("\"'*`").strip()
    if content.lower().rstrip(".") in ("", "none", "n/a", "content"):
        return "", ok, False
    words = content.split()
    cut = len(words) > MAX_STRATEGY_WORDS
    if cut:
        content = " ".join(words[:MAX_STRATEGY_WORDS])
    return content, ok, cut


def format_strategy(strategy):
    """The strategy as it is written into the strategist's conversation and trained on."""
    return "Strategy: %s" % (strategy or "None")


def run_episode(scenario, llm, mcfg, strategist=None, settle_strategy=True):
    """Play one meeting. strategist=None is the no-strategist control: the chair's prompts
    are then exactly those of every other baseline's control."""
    m = meeting.Meeting(scenario, llm, mcfg)
    messages = prompts.strategist_start(scenario) if strategist else []
    seen, steps = 0, []
    while True:
        state = m.advance()
        if state == "done":
            break
        kind = "settle" if state == "closing" else "speak"
        strategy, hint = None, None
        if strategist and (kind == "speak" or settle_strategy):
            messages.append({"role": "user", "content": prompts.strategist_user(
                scenario, m.transcript[seen:], kind, first=not steps)})
            seen = len(m.transcript)
            raw = strategist.propose(messages)
            strategy, ok, cut = parse_strategy(raw)
            messages.append({"role": "assistant", "content": format_strategy(strategy)})
            hint = prompts.strategy_hint(scenario, strategy)
            steps.append({"index": len(steps) + 1, "turn": m.t + 1, "kind": kind,
                          "strategy": strategy, "raw": raw, "followed_format": ok,
                          "cut": cut, "words": len(strategy.split())})
        if kind == "settle":
            m.chair_settle(hint, strategy=strategy)
            break                           # a closing turn ends the meeting either way
        m.chair_speak(hint, strategy=strategy)

    record = m.record()
    record["epo"] = {
        "strategist": getattr(strategist, "label", None),
        "steps": steps,
        "messages": messages,
        # what happened after the last strategy (the chair's settlement), for the PRM
        "closing_turns": prompts.render_dialogue(scenario, m.transcript[seen:])
        if strategist and m.transcript[seen:] else "",
        "score": record["summary"]["checks_frac"],
    }
    return record


def run_many(jobs, play, workers, on_done, seed=None):
    """Run play(job) for every job and hand each result to on_done(job, result), in the
    main thread and in the order of `jobs`. workers > 1 plays jobs in parallel threads; a
    model in this process batches what they ask for (localmodel.py).

    seed: a tuple such as (1, "collect", 1). Each job is seeded from it and its own key,
    so it replays the same whatever ran before it or beside it."""
    localmodel.run_jobs(jobs, play, workers, on_done, None if seed is None else (
        lambda job: runlog.set_seed(runlog.episode_seed(*seed, job["key"]))))


def strategy_stats(records):
    """How the strategies in a set of meetings look: used by every step's results.json."""
    steps = [st for r in records for st in r["epo"]["steps"]]
    texts = [st["strategy"].strip().lower() for st in steps if st["strategy"]]
    n = len(steps)
    if not n:
        return {"strategies": 0}
    counts = collections.Counter(texts)
    by_kind = collections.Counter(st["kind"] for st in steps)
    return {
        "strategies": n,
        "per_meeting": round(n / max(1, len(records)), 3),
        "by_turn_kind": dict(by_kind),
        "empty": round(sum(not st["strategy"] for st in steps) / n, 4),
        "followed_format": round(sum(st["followed_format"] for st in steps) / n, 4),
        "cut_at_%d_words" % MAX_STRATEGY_WORDS: round(sum(st["cut"] for st in steps) / n, 4),
        "mean_words": round(sum(st["words"] for st in steps) / n, 2),
        "over_10_words": round(sum(st["words"] > 10 for st in steps) / n, 4),
        # share of strategies that are not a repeat of an earlier identical string
        "unique": round(len(counts) / max(1, len(texts)), 4),
        "most_common": [[t, c] for t, c in counts.most_common(5)],
    }
