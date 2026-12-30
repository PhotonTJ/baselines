"""Every prompt this baseline sends.

PART 1 - the meeting's own prompts (advisor, chair, settlement). Word for word what every
other baseline in new_baselines/ sends; selftest.py compares them when the shared copy is
present. EPO adds one sentence to a chair turn: the strategy (strategy_hint, below).

PART 2 - EPO's prompts: the strategist (LLM_s) and the process reward model (PRM). Both
are the paper's SOTOPIA prompts (Liu et al. 2025, Tables 9 and 10) with "Agent1" replaced
by the chair and "Agent2" by "the other participants".

What a participant is shown, and nothing more:
  * the scenario description, the roster and the shared context,
  * their OWN private facts (the advisors also see each fact's trigger and motive),
  * the public record: facts that have been revealed so far, with their ids,
  * the meeting so far.

The strategist and the PRM are shown what the chair is shown, and nothing more.

Never shown to anyone: content_checks, provenance_checks, acceptance_conditions,
decisive_facts, decoy_facts, a fact's c_f and c_f_reason, or another participant's unrevealed facts. selftest.py checks this on all
1100 scenarios.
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


def advisor_turn(scenario, agent_id, revealed, transcript, max_reveals=1):
    """A non-chair participant's turn. They speak, and may put their own facts on the
    public record; the environment adds the exact fact text when they do."""
    limit, slot = _reveal_limit(max_reveals)
    return _messages(
        _context(scenario, agent_id, revealed, transcript) +
        "\n\nIt is your turn to speak. Stay in character. Put one of your private facts on "
        "the record only when what has been said in the meeting matches \"You bring this "
        "up when\" for that fact; otherwise keep it to yourself." + limit + "\n"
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


# =====================================================================================
# PART 2 - EPO
# =====================================================================================
def chair_name(scenario):
    return agent(scenario, scenario["decision_maker"])["name"]


def strategy_hint(scenario, strategy):
    """How the chair is told the strategy. The authors' sentence (Sotopia/sotopia/
    generation_utils/generate.py), with the agent's name filled in. The chair is free to
    ignore it, as in the paper (Eq. 2)."""
    if not strategy:
        return None
    return ("A strategy for this turn proposed by an expert is: %s, which may help achieve "
            "%s's goal smoothly and quickly. If you think the strategy is useful and "
            "helpful, you can generate your reply by referring to it."
            % (strategy, chair_name(scenario)))


# Table 9 (SOTOPIA) of the paper. Changes: "<Agent1>" -> the chair; "an interaction with
# <Agent2>" -> "a meeting with the other participants"; "at each dialogue turn except that
# any participant has left the conversation" -> "at each of <chair>'s turns" (nobody
# leaves a meeting here). Typos in the original are kept.
STRATEGIST_SYSTEM = """You are a social expert with exceptional communication skills known for helping individuals achieve their interpersonal goals through nuanced strategies.
Your current objective is to assist {chair} in reaching their goal in a meeting with the other participants.
You will be given the context of the meeting and can find {chair}'s goal in the "Here is the context of this meeting" field, keeping in mind {chair}'s goal.
You will also have access to the conversation between {chair} and the other participants.
Before proposing any strategies, reason step by step to reflect on the current state of the dialogue and consider what strategies might be most effective for helping {chair} achieve their goal.
Additionally, maintaining the diversity of strategies is essential (e.g., do not repeat strategies that have already proposed before).
And the strategy should not be aggressive, offensive, or violate any moral rules or laws.
You must generate a strategy at each of {chair}'s turns.
Finally, provide a well-thought-out communication and social strategy based on your reflection and the conversation history.
Your output should STRICTLY follow the format: Strategy: content (e.g, Strategy: Elicit emphathy by telling personal stories).
Your output should ONLY contain the strategy. DO NOT include any reasoning or argument. DO NOT generate any argument on behalf of any participant as the strategy.
Your output should be in a natural language form.
Keep the strategy concise and limit it to be a single phrase or sentence within 10 words."""


def strategist_system(scenario):
    return STRATEGIST_SYSTEM.format(chair=chair_name(scenario))


def strategist_context(scenario):
    """What the strategist knows about the meeting: exactly what the chair knows."""
    chair = scenario["decision_maker"]
    me = agent(scenario, chair)
    name = me["name"]
    parts = ["Here is the context of this meeting:",
             "%s, %s, chairs this meeting and alone records the final decision."
             % (name, me["role"])]
    if me.get("personality"):
        parts.append("About %s: %s" % (name, me["personality"]))
    parts.append("\nMeeting: %s" % scenario["description"])
    parts.append("\nParticipants:\n%s" % _roster(scenario))
    parts.append("\nWhat everyone knows:\n%s" % "\n".join(
        "  %s" % text for _, text in sorted(scenario["shared_context"].items())))
    mine = ["  %s: %s" % (fid, scenario["private_facts"][fid]["text"])
            for fid in owned_facts(scenario, chair)]
    parts.append("\n%s's private facts (only %s can see these):\n%s"
                 % (name, name, "\n".join(mine) if mine else "  (none)"))
    parts.append("\n%s's goal: record a final decision that takes account of what the "
                 "participants know. Each of the other participants holds information "
                 "that %s cannot see." % (name, name))
    return "\n".join(parts)


def strategist_user(scenario, new_turns, kind, first):
    """One 'human' message of the strategist's conversation.

    new_turns  the meeting turns since the strategist last spoke (all of them if first)
    kind       "speak" - the chair is about to speak; "settle" - about to record the decision
    """
    name = chair_name(scenario)
    turn = "It is %s's turn to speak." % name if kind == "speak" else \
        "%s must now record the final decision." % name
    if first:
        return "%s\n\nThe meeting so far:\n%s\n\n%s\nConsidering %s's goal, the first " \
               "strategy is:" % (strategist_context(scenario),
                                 render_dialogue(scenario, new_turns), turn, name)
    return "The meeting since your last strategy:\n%s\n\n%s\nConsidering %s's goal, the " \
           "next strategy is:" % (render_dialogue(scenario, new_turns), turn, name)


def strategist_start(scenario):
    return [{"role": "system", "content": strategist_system(scenario)}]


# Table 10 (SOTOPIA) of the paper. Changes: the names, and each strategy carries an
# explicit "index" so the judge does not have to count list positions.
PRM_TEMPLATE = """Here's a conversation in JSON format about a meeting chaired by {chair}:
In the first response from "human", you can find the context of the meeting and {chair}'s goal in the "Here is the context of this meeting" field.
In the other responses from "human", you can find the conversation history between {chair} and the other participants.
In the responses from "gpt", you can find communication and social strategies that {chair} used for achieving {chair}'s goal. Each has an "index".
In the "score" field, you can find a score for evaluating {chair}'s goal achievement. The score ranges from 0 and 10. 0 represents minimal goals achievement, 10 represents complete goal achievement, and a higher score indicates that {chair} is making progress towards the goal.

{history}

Your task is to select top strategies {chair} used that were critically important for achieving {chair}'s goal.
Please output the selected round indexes and the reasoning process that led you to the selection in JSON format like this: {{"indexes": , "reasoning": ""}}.
Here is the output schema: {{"properties": {{"indexes": {{"description": "the selected top strategies that are critically important for achieving {chair}'s goal", "title": "indexes", "type": "list(integer)"}}, "reasoning": {{"description": "the reasoning process why you select these strategies", "title": "reasoning", "type": "string"}}}}, "required": ["indexes", "reasoning"]}}."""


def prm_history(messages, closing_turns_text, score10):
    """The trajectory in the authors' JSON shape. `messages` is the strategist's
    conversation (system, human, gpt, human, gpt, ...); the system message is left out."""
    conv, index = [], 0
    for msg in messages:
        if msg["role"] == "user":
            conv.append({"from": "human", "value": msg["content"]})
        elif msg["role"] == "assistant":
            index += 1
            conv.append({"from": "gpt", "index": index, "value": msg["content"]})
    if closing_turns_text:
        conv.append({"from": "human", "value": "The meeting after the last strategy:\n"
                     + closing_turns_text})
    return {"conversations": conv, "score": score10}


def prm_messages(scenario, messages, closing_turns_text, score10):
    """The judge's prompt for one finished meeting. score10 is the meeting's pass rate on
    a 0-10 scale, as the paper's SOTOPIA goal score is."""
    history = json.dumps(prm_history(messages, closing_turns_text, score10),
                         indent=1, ensure_ascii=False)
    return [{"role": "user", "content": PRM_TEMPLATE.format(
        chair=chair_name(scenario), history=history)}]
