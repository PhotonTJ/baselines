"""From kept meetings to training examples.

THE PAPER'S RULE (4.3; released code `construct_train_data`): every action becomes one
example whose input is the PLAIN prompt of that moment - never the prompt the expert was
actually sent - and whose output is the action. The strategy text is therefore in no
example: the student learns to act, from the ordinary prompt, the way the expert acted
with help.

Here:
    input    the shared prompt for that participant at that turn (prompts.advisor_turn /
             chair_turn / chair_settle with instruction=None), rebuilt from the meeting
             record: what was on the record and what had been said before the turn
    output   the action as the meeting understood it
               the chair speaking   what it said
               another participant  {"say": ..., "reveal": [...]}  with only the reveals
                                    the meeting accepted (the paper re-serialises the
                                    action the same way)
               the settlement       the settlement JSON

WHICH ACTIONS (--corpus_actions)
    spoken (chosen, O9)   spoken turns only. The chair's settlement is not trained on.
    all                   the settlement too (the paper trains on every action).

WHOSE ACTIONS: --who all (chosen, O1): every participant's. --who chair: the chair's only.

A turn with nothing in it (the model returned an empty reply) is not an example. A
participant's reply that was not the JSON asked for is still an example, in the form the
meeting gave it (what was said, no reveal); results.json counts these.

`check` refuses a corpus in which any example contains strategy text, or whose input is
not exactly the shared prompt.
"""
import json
import random

import omega_prompts
import prompts


def examples(scenario, record, who="all", actions="spoken"):
    """Every training example of one kept meeting."""
    out, revealed, said = [], {}, []
    chair = scenario["decision_maker"]
    repaired = {p["t"] for p in record.get("problems", [])
                if p["what"].startswith("advisor ")}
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
        wanted = (who == "all" or is_chair) and turn["text"].strip() and (
            turn["kind"] == "say" or (turn["kind"] == "settle" and actions == "all"))
        if wanted:
            omega = turn.get("omega") or {}
            out.append({
                "uid": record["uid"], "attempt": record.get("attempt"), "t": turn["t"],
                "agent": turn["speaker"], "role": "chair" if is_chair else "other",
                "kind": turn["kind"], "strategy": omega.get("strategy", "nsc"),
                "reply_was_repaired": turn["t"] in repaired,
                "messages": messages, "target": target})
        for fid in turn["reveal"]:
            revealed[fid] = turn["t"]
        said.append(turn)
    return out


def leaks(example):
    """Strategy text found in an example (there must be none)."""
    text = "\n".join(m["content"] for m in example["messages"]) + "\n" + example["target"]
    return [mark for mark in omega_prompts.LEAK_MARKS if mark in text]


def check(items):
    """Raise if any example carries strategy text."""
    bad = [(e["uid"], e["t"], leaks(e)) for e in items if leaks(e)]
    if bad:
        raise SystemExit("strategy text found in %d training example(s), e.g. %s. The "
                         "corpus must hold plain prompts only." % (len(bad), bad[:3]))


def split_random(items, share, seed):
    """The released script's --val_size: a random `share` of the EXAMPLES is held out.
    (Examples of one meeting can land on both sides; --val_split scenario avoids that.)"""
    order = list(range(len(items)))
    random.Random(seed).shuffle(order)
    n_val = int(round(share * len(items)))
    if len(items) > 1:
        n_val = min(max(n_val, 1), len(items) - 1)
    held = set(order[:n_val])
    return ([e for i, e in enumerate(items) if i not in held],
            [e for i, e in enumerate(items) if i in held])


def split_by_scenario(items, share, seed):
    """Hold out whole scenarios, so no meeting is on both sides."""
    uids = sorted({e["uid"] for e in items})
    random.Random(seed).shuffle(uids)
    n_val = min(max(int(round(share * len(uids))), 1), max(1, len(uids) - 1))
    held = set(uids[:n_val])
    return ([e for e in items if e["uid"] not in held],
            [e for e in items if e["uid"] in held])


def describe(items):
    """Counts for results.json."""
    def count(key):
        out = {}
        for e in items:
            out[e[key]] = out.get(e[key], 0) + 1
        return dict(sorted(out.items()))
    words = [len(e["target"].split()) for e in items]
    return {"examples": len(items), "scenarios": len({e["uid"] for e in items}),
            "meetings": len({(e["uid"], e["attempt"]) for e in items}),
            "by_role": count("role"), "by_kind": count("kind"),
            "by_strategy_of_the_expert": count("strategy"),
            # the expert's reply was not the JSON asked for; the example holds what the
            # meeting made of it, in the right format
            "from_replies_that_were_not_valid_json": sum(
                1 for e in items if e.get("reply_was_repaired")),
            "mean_target_words": round(sum(words) / len(words), 2) if words else None}


def save(path, items):
    with open(path, "w", encoding="utf-8") as f:
        for e in items:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
