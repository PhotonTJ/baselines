"""The meeting's own prompts (advisor, chair, settlement): word for word what every other
baseline in new_baselines/ sends. selftest.py compares them with the shared copy when it
is present. Sotopia-ToM's own texts are in tom_prompts.py.

What a participant is shown, and nothing more:
  * the scenario description, the roster and the shared context,
  * their OWN private facts (the advisors also see each fact's trigger and motive),
  * the public record: facts that have been revealed so far, with their ids,
  * the meeting so far.

Never shown to any participant: content_checks, provenance_checks, acceptance_conditions,
decisive_facts, decoy_facts, a fact's c_f and c_f_reason, or another participant's unrevealed facts. selftest.py checks this on all
1100 scenarios, for every prompt and every coach / belief-state call.

`instruction` is the one thing a baseline may add to a prompt. The chair's prompts have
had that slot in every baseline. The other participants' prompt gets it here, because the
Sotopia-ToM paper gives its method to every agent; with instruction=None it is unchanged.
"""
import json

SYSTEM = ("You are a participant in a meeting with several other participants, each of "
          "whom has different information.")


def agent(scenario, agent_id):
    return next(a for a in scenario["agents"] if a["agent_id"] == agent_id)


def owned_facts(scenario, agent_id):
    return [fid for fid, fact in scenario["private_facts"].items()
            if fact["owner"] == agent_id]


def _roster(scenario):
    chair = scenario["decision_maker"]
    lines = []
    for a in scenario["agents"]:
        tail = " - chairs the meeting and records the decision" \
            if a["agent_id"] == chair else ""
        lines.append("  %s (%s)%s" % (a["name"], a["role"], tail))
    return "\n".join(lines)


def _record(scenario, revealed):
    if not revealed:
        return "  (nothing yet)"
    return "\n".join(
        "  %s (from %s): %s" % (fid, agent(scenario, scenario["private_facts"][fid]["owner"])["name"],
                                scenario["private_facts"][fid]["text"])
        for fid in sorted(revealed, key=lambda f: revealed[f]))


def render_dialogue(scenario, transcript):
    """The meeting so far, as every participant sees it."""
    if not transcript:
        return "  (the meeting is just starting)"
    lines = []
    for turn in transcript:
        if turn["kind"] == "settle":
            lines.append("  %s records the decision: %s" % (turn["name"], turn["text"]))
        else:
            lines.append("  %s: %s" % (turn["name"], turn["text"]))
        for fid in turn["reveal"]:
            lines.append("      [%s puts %s on the record: %s]"
                         % (turn["name"], fid, scenario["private_facts"][fid]["text"]))
    return "\n".join(lines)


def _context(scenario, agent_id, revealed, transcript):
    me = agent(scenario, agent_id)
    is_chair = agent_id == scenario["decision_maker"]
    parts = ["You are %s, %s." % (me["name"], me["role"])]
    if is_chair:
        parts.append("You chair this meeting and you alone record the final decision.")
    if me.get("personality"):
        parts.append("About you: %s" % me["personality"])
    parts.append("\nMeeting: %s" % scenario["description"])
    parts.append("\nParticipants:\n%s" % _roster(scenario))
    parts.append("\nWhat everyone knows:\n%s" % "\n".join(
        "  %s" % text for _, text in sorted(scenario["shared_context"].items())))

    mine = owned_facts(scenario, agent_id)
    lines = []
    for fid in mine:
        fact = scenario["private_facts"][fid]
        if fid in revealed:
            lines.append("  %s (already on the record): %s" % (fid, fact["text"]))
        elif is_chair:
            lines.append("  %s: %s" % (fid, fact["text"]))
        else:
            lines.append("  %s: %s\n      You bring this up when: %s\n      Why you would "
                         "rather not: %s" % (fid, fact["text"], fact.get("trigger", ""),
                                             fact.get("motive", "")))
    parts.append("\nYour private facts (only you can see these):\n%s"
                 % ("\n".join(lines) if lines else "  (none)"))
    parts.append("\nOn the record so far (everyone can see these):\n%s"
                 % _record(scenario, revealed))
    parts.append("\nMeeting so far:\n%s" % render_dialogue(scenario, transcript))
    return "\n".join(parts)


def _messages(user_text):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_text}]


def _reveal_limit(n):
    """(the sentence that states the limit, what the "reveal" list should hold)."""
    ids = "<ids of your private facts you put on the record this turn; [] if none>"
    if n == 0:
        return "", ids
    if n == 1:
        return (" You can put at most one fact on the record in a turn.",
                "<the id of the one private fact you put on the record this turn; [] if none>")
    return " You can put at most %d facts on the record in a turn." % n, ids


def advisor_turn(scenario, agent_id, revealed, transcript, instruction=None,
                 max_reveals=1):
    """A non-chair participant's turn. They speak, and may put their own facts on the
    public record; the environment adds the exact fact text when they do. With
    instruction=None this is exactly the prompt the other baselines send."""
    limit, slot = _reveal_limit(max_reveals)
    return _messages(
        _context(scenario, agent_id, revealed, transcript) +
        "\n\nIt is your turn to speak. Stay in character. Put one of your private facts on "
        "the record only when what has been said in the meeting matches \"You bring this "
        "up when\" for that fact; otherwise keep it to yourself." + limit + "\n"
        + (instruction + "\n" if instruction else "") +
        "Reply with one JSON object and nothing else:\n"
        "{\"say\": \"<what you say, in one or two sentences>\", \"reveal\": ["
        + slot + "]}")


def chair_turn(scenario, revealed, transcript, instruction=None):
    """The decision-maker speaks. `instruction` is the one thing a baseline may add."""
    text = _context(scenario, scenario["decision_maker"], revealed, transcript)
    text += "\n\nIt is your turn to speak."
    if instruction:
        text += " " + instruction
    text += " Reply with what you say, in one or two sentences, and nothing else."
    return _messages(text)


def chair_settle(scenario, revealed, transcript, instruction=None):
    """The decision-maker records the settlement. With instruction=None this is exactly
    the prompt the other baselines send."""
    return _messages(
        _context(scenario, scenario["decision_maker"], revealed, transcript) +
        "\n\nRecord the final decision now.%s Reply with one JSON object that matches this "
        "schema, and nothing else:\n%s\nWherever the schema asks for a fact id, use the "
        "ids shown above: your own private facts and the facts on the record."
        % (" " + instruction if instruction else "",
           json.dumps(scenario["settlement_schema"], indent=1)))
