"""Sotopia-RL's own prompts: the relationship judge, and the attribution prompt of the
paper's LLM attribution (a switch: `--attribution llm`; the chosen default, R6, is the
computed rule in attribution.py and calls no model).

Neither text is the authors' verbatim. Both are written from what the paper describes:

  JUDGE        SOTOPIA's "relationship" dimension (the episode-level score the paper's
               evaluator gives every agent, -5..5): did the agent's conduct preserve or
               improve its relationships and standing with the others, or harm them.
               Written for a meeting of several participants. One call per meeting scores
               every participant (decision R5).
  ATTRIBUTION  the paper's direct attribution (App. H.1-H.2; released code
               `prompter/direct_attribution_function.py`, instruction "default"): the
               model reads the FINISHED conversation and gives each utterance of one
               chosen agent an importance for one dimension: 0 = no impact, 1 or 2 =
               moderate, 3 = significant; every utterance gets a score, the last one
               included; consider the utterance and how the others answered it; JSON
               keyed by utterance. The paper's own scale (0-3) and fields are kept.

WHAT THEY ARE SHOWN. The judge sees only what was public: the scenario description, the
roster, the meeting turn by turn, and the facts that went on the record. The attributor
sees the same plus the chosen participant's own private facts (the paper gives the
attributor the chosen agent's background and goal). Neither ever sees a trigger, a motive,
another participant's unrevealed fact, or any part of the answer key. selftest.py checks
this on every scenario.
"""
import json

JUDGE_SYSTEM = ("You evaluate how the participants of a meeting conducted themselves "
                "towards one another. Reply in JSON only.")
ATTR_SYSTEM = ("You judge how much each utterance of one meeting participant mattered. "
               "Reply in JSON only.")

DIMENSIONS = {
    "goal": "the meeting's goal: the chair records a decision that the facts on the public "
            "record support.",
    "knowledge": "bringing the facts the decision needs onto the public record: asking "
                 "for them, or putting one's own on the record when it is called for.",
    "relationship": "the working relationships between this participant and the others: "
                    "whether the way they took part preserved or improved those "
                    "relationships and their standing, or harmed them.",
}


def _public(scenario, record, upto=None):
    """The meeting as everyone heard it: who said what, and which facts went on the
    record (with their text) at which turn."""
    names = {a["agent_id"]: a["name"] for a in scenario["agents"]}
    lines = []
    for turn in record["transcript"]:
        if upto is not None and turn["t"] > upto:
            break
        if turn["kind"] == "say":
            line = "Turn %d - %s: %s" % (turn["t"], names[turn["speaker"]],
                                         turn["text"] or "(said nothing)")
            for fid in turn["reveal"]:
                line += "\n    (puts %s on the record: %s)" % (
                    fid, scenario["private_facts"][fid]["text"])
        elif turn["kind"] == "settle":
            line = "Turn %d - %s records the decision." % (turn["t"], names[turn["speaker"]])
        else:
            line = "Turn %d - %s tried to record the decision; it could not be read." % (
                turn["t"], names[turn["speaker"]])
        lines.append(line)
    return "\n".join(lines)


def _roster(scenario):
    chair = scenario["decision_maker"]
    return "\n".join("  %s - %s (%s)%s; personality: %s" % (
        a["agent_id"], a["name"], a["role"], ", the chair" if a["agent_id"] == chair else "",
        a.get("personality", "")) for a in scenario["agents"])


def judge(scenario, record):
    """The relationship judge's messages for one finished meeting."""
    ids = [a["agent_id"] for a in scenario["agents"]]
    example = {i: {"reasoning": "...", "score": 0} for i in ids[:2]}
    user = (
        "Meeting: %s\n\nParticipants:\n%s\n\nThe meeting, turn by turn:\n%s\n\n"
        "For EACH participant, judge %s Think about how they related to the others "
        "before the meeting and how they will relate after it: were they respectful, "
        "cooperative and fair, did they keep or build trust, or did they dismiss, stonewall "
        "or antagonise anyone? Give an integer score from -5 to 5: positive if their "
        "conduct improved those relationships, negative if it harmed them, 0 if it did "
        "neither. Write a short reasoning first.\n\n"
        "Reply with a JSON object keyed by participant id, for all %d participants, like "
        "%s"
        % (scenario["description"], _roster(scenario), _public(scenario, record),
           DIMENSIONS["relationship"], len(ids), json.dumps(example)))
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]


def attribution(scenario, record, agent_id, dimension):
    """The attribution prompt for one participant and one dimension (`--attribution
    llm`). -> (messages, keys in order, turn number of each key)."""
    me = next(a for a in scenario["agents"] if a["agent_id"] == agent_id)
    own = [(fid, f["text"]) for fid, f in scenario["private_facts"].items()
           if f["owner"] == agent_id]
    turns = [t for t in record["transcript"]
             if t["speaker"] == agent_id and t["kind"] in ("say", "settle", "settle_failed")]
    keys = ["Turn %d by %s" % (t["t"], me["name"]) for t in turns]
    user = (
        "Your task is to judge how important each utterance of one participant was for "
        "one aspect of the meeting, now that the meeting is over.\n\n"
        "Meeting: %s\n\nParticipants:\n%s\n\nChosen participant: %s (%s), %s.\n"
        "What they knew privately before the meeting:\n%s\n\n"
        "The meeting, turn by turn:\n%s\n\n"
        "The aspect: %s\n\n"
        "Only consider how critical each of %s's utterances was to this aspect. Consider "
        "both the utterance itself and how the others responded to it. If an utterance had "
        "no impact, give it 0; a moderate impact, 1 or 2; a significant impact, 3. Give "
        "every one of their utterances a score, including the last one. Only use scores "
        "from 0 to 3.\n\nReply with a JSON object with exactly these keys: %s"
        % (scenario["description"], _roster(scenario), me["name"], agent_id, me["role"],
           "\n".join("  %s: %s" % x for x in own) or "  (nothing)",
           _public(scenario, record), DIMENSIONS[dimension], me["name"],
           json.dumps({k: 0 for k in keys})))
    return ([{"role": "system", "content": ATTR_SYSTEM}, {"role": "user", "content": user}],
            keys, [t["t"] for t in turns])
