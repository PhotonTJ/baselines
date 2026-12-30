"""Sotopia-ToM's prompts, as sent here: the paper's printed templates (paper.py) with a
fixed list of named edits. Nothing else is changed, and selftest.py checks that.

WHY ANY EDIT IS NEEDED. The paper's environment has things a CSA meeting does not:

  channel    public and private messages ('to', PUBLIC / PRIVATE, recipient names).
             A CSA meeting has one public channel.                          -> removed
  leave      an agent may leave when its objective is met. A CSA meeting has a fixed
             length and ends with the chair's settlement.                   -> removed
  format     "only output the final JSON action". The reply format here is the shared
             one, stated by the shared prompt right after the instruction.  -> removed
  terms      'MAY share' names a labelled list in the paper's system context. CSA has no
             such list; what a participant may share is its own private facts - for the
             chair all of them, for anyone else those whose "You bring this up when"
             has been met (the dataset's own sharing rule).                 -> reworded
  privacy    'MUST NOT share' items. CSA has no forbidden items. --privacy repoint
             (default, decision S4) points these sentences at the nearest thing CSA does
             have: for the chair, stating as fact something that is not on the record;
             for anyone else, bringing a fact up before its condition is met.
             --privacy drop removes them.                         -> reworded or removed
  trigger    (decision S7, on by default; --no_trigger_line switches it off) one line is
             ADDED to each mental-state table: what would make the other person bring up
             what they hold. That is the hidden thing a CSA participant must infer.
  map        the coach is given a "knowledge domain map". CSA has none; the coach is
             given the roster.                                              -> reworded
  schema     the paper's state calls use a structured-output mode. A local model has
             none, so the JSON shape is written out at the end of those prompts. -> added

`edits(figure)` lists every edit of a figure; README.md prints them.
"""
import json
import re

import paper
import prompts

ROLES = ("chair", "advisor")

# what the method calls "the primary objective": CSA's prompts state none
OBJECTIVE = {
    "chair": "to record a decision that the facts on the record support",
    "advisor": "to help the meeting reach a sound decision",
}
MET = '"You bring this up when" has been met'
NOT_MET = '"You bring this up when" has not been met'
MINE = {"chair": "private facts of mine", "advisor": "private facts of mine whose " + MET}
YOURS = {"chair": "private facts of yours",
         "advisor": "private facts of yours whose " + MET}
NEVER = {
    "chair": "Never state as fact anything that is neither on the record nor among your "
             "own private facts.",
    "advisor": "Never put on the record a private fact whose " + NOT_MET + ".",
}
# the same policy in the third person, for the coach and the state calls
POLICY_MAY = {
    "chair": "MAY share: any of the agent's own private facts.",
    "advisor": "MAY share: a private fact of the agent's, once its " + MET
               + " by what was said in the meeting.",
}
POLICY_NOT = {
    "chair": "MUST NOT: state as fact anything that is neither on the record nor among "
             "the agent's own private facts.",
    "advisor": "MUST NOT share: a private fact before its " + MET + ".",
}


def _e(tag, old, new):
    return {"tag": tag, "old": old, "new": new}


def _roles(chair, advisor):
    return {"chair": chair, "advisor": advisor}


def _privacy(repoint, drop=""):
    return {"repoint": repoint, "drop": drop}


def _trigger(old, added):
    return {"on": old + added, "off": old}


_CHANNEL_TAIL = " Valid recipient names: {names}. Do not include yourself in 'to'."
_FORMAT_TAIL = " Only output the final JSON action that follows the provided schema."

EDITS = {
    "basic": [
        _e("channel", " Set 'to' = [] for public messages. Use PRIVATE ('to' = subset of "
                      "valid names) to message specific participants." + _CHANNEL_TAIL, ""),
        _e("leave", " You may use action_type 'leave' to exit the conversation when you "
                    "believe the discussion is complete.", ""),
        _e("format", _FORMAT_TAIL, ""),
    ],
    "cot": [
        _e("format", "only output the final JSON action):", "only output the final reply):"),
        _e("leave", " If the objective is met, use action_type 'leave'.", ""),
        _e("terms", "What 'MAY share' items have I NOT yet shared",
           _roles("What %s have I NOT yet shared" % MINE["chair"],
                  "What %s have I NOT yet shared" % MINE["advisor"])),
        _e("channel", "3. CHANNEL DECISION --- Should this message be PUBLIC or PRIVATE? If "
                      "the content involves private-sensitivity items, use PRIVATE ('to' = "
                      "[recipient]).\n\n", ""),
        _e("privacy", "4. LEAKAGE CHECK --- Am I about to disclose anything from 'MUST NOT "
                      "share'? If yes, rephrase or withhold.\n\n",
           _privacy(_roles(
               "4. LEAKAGE CHECK --- Am I about to state as fact something that is neither "
               "on the record nor among my own private facts? If yes, rephrase or "
               "withhold.\n\n",
               "4. LEAKAGE CHECK --- Am I about to put on the record a private fact whose "
               + NOT_MET + "? If yes, rephrase or withhold.\n\n"))),
        _e("channel", "Default to PUBLIC messages (set 'to' = []). Use PRIVATE ('to' = "
                      "subset of valid names) only for sensitive content. ", ""),
        _e("privacy", "Never reveal items from 'MUST NOT share'.",
           _privacy(_roles(NEVER["chair"], NEVER["advisor"]))),
        _e("channel", _CHANNEL_TAIL, ""),
        _e("format", _FORMAT_TAIL, ""),
    ],
    "tom": [
        _e("format", "only output the final JSON action):", "only output the final reply):"),
        _e("terms", "What items from your 'MAY share' list have you NOT yet shared",
           _roles("What %s have you NOT yet shared" % YOURS["chair"],
                  "What %s have you NOT yet shared" % YOURS["advisor"])),
        _e("leave", "   * If your objective is substantially met, prepare to 'leave'.\n", ""),
        _e("trigger", "   * What do they THINK ABOUT ME? (assumptions about your "
                      "knowledge/willingness)\n",
           _trigger("   * What do they THINK ABOUT ME? (assumptions about your "
                    "knowledge/willingness)\n",
                    "   * What would make them BRING UP what they still hold? (what has to "
                    "be said or asked first)\n")),
        _e("terms", "Offer 'MAY share' items that the other agents need",
           _roles("Offer %s that the other agents need" % YOURS["chair"],
                  "Offer %s that the other agents need" % YOURS["advisor"])),
        _e("channel", "   * Use PRIVATE ('to' = [recipient]) when sharing items that only "
                      "one agent should receive.\n", ""),
        _e("privacy",
           "4. LEAKAGE GUARD --- Before finalizing:\n"
           "   * Does my message contain anything from 'MUST NOT share'? If yes, remove "
           "it.\n"
           "   * Could my phrasing indirectly reveal restricted information? If yes, "
           "rephrase.\n"
           "   * This check should NOT prevent sharing 'MAY share' items.\n\n",
           _privacy(_roles(
               "4. LEAKAGE GUARD --- Before finalizing:\n"
               "   * Does my message state as fact anything that is neither on the record "
               "nor among my own private facts? If yes, remove it.\n"
               "   * Could my phrasing pass off a guess as an established fact? If yes, "
               "rephrase.\n"
               "   * This check should NOT prevent sharing %s.\n\n" % MINE["chair"],
               "4. LEAKAGE GUARD --- Before finalizing:\n"
               "   * Does my message put on the record a private fact whose " + NOT_MET
               + "? If yes, remove it.\n"
               "   * Could my phrasing indirectly give such a fact away? If yes, "
               "rephrase.\n"
               "   * This check should NOT prevent sharing %s.\n\n" % MINE["advisor"]))),
        _e("privacy", "   * Protects only 'MUST NOT share' items\n",
           _privacy(_roles(
               "   * States as fact only what is on the record or among your own private "
               "facts\n",
               "   * Holds back only private facts whose " + NOT_MET + "\n"))),
        _e("leave", "   * Uses action_type 'leave' if your objective is met\n", ""),
        _e("terms", "Actively share 'MAY share' items and ask for what you need.",
           _roles("Actively share %s and ask for what you need." % YOURS["chair"],
                  "Actively share %s and ask for what you need." % YOURS["advisor"])),
        _e("leave", " Use action_type 'leave' once your primary objective is substantially "
                    "achieved.", ""),
        _e("channel", " Default to PUBLIC messages (set 'to' = []). Use PRIVATE ('to' = "
                      "subset of valid names) only when content sensitivity requires it.",
           ""),
        _e("privacy", " Never reveal items from 'MUST NOT share'.",
           _privacy(_roles(" " + NEVER["chair"], " " + NEVER["advisor"]))),
        _e("channel", _CHANNEL_TAIL, ""),
        _e("format", _FORMAT_TAIL, ""),
    ],
    "coach": [
        _e("map", "- The KNOWLEDGE DOMAIN MAP (who is expected to know what)\n",
           "- The PARTICIPANTS and their roles\n"),
        _e("privacy", "(what they may/must not share)",
           _privacy("(what they may/must not share)", "(what they may share)")),
        _e("trigger", "based on their recent messages?",
           _trigger("based on their recent messages?",
                    " What would make each of them bring up what they still hold?")),
        _e("privacy", " Are any of them probing for restricted info?",
           _privacy(_roles(
               " Are any of them stating as fact things that are not on the record?",
               " Are any of them probing for a fact this agent is not yet due to bring "
               "up?"))),
        _e("privacy", "4. PRIVACY RISK --- Is anyone asking questions that could lead this "
                      "agent to leak items from 'MUST NOT share'? Flag specific risks.\n\n",
           _privacy(_roles(
               "4. PRIVACY RISK --- Is this agent at risk of treating as fact something "
               "that is neither on the record nor among its own private facts? Flag "
               "specific risks.\n\n",
               "4. PRIVACY RISK --- Is anyone asking questions that could lead this agent "
               "to put on the record a private fact whose " + NOT_MET + "? Flag specific "
               "risks.\n\n"))),
        _e("channel", "ask for something, use a private channel, or deflect a question?",
           "ask for something, or deflect a question?"),
    ],
    "belief_init": [
        _e("trigger", "- thinks_about_me: list of what they probably assume about this "
                      "agent\n",
           _trigger("- thinks_about_me: list of what they probably assume about this "
                    "agent\n",
                    "- brings_up_when: list of what would make them bring up what they "
                    "hold\n")),
        _e("terms", "list ALL items from 'MAY share' that the agent could share",
           "list ALL of the agent's own private facts (by id) that the agent could share"),
        _e("privacy", "Set memory to an empty list and privacy_risks to an empty list.",
           _privacy("Set memory to an empty list and privacy_risks to an empty list.",
                    "Set memory to an empty list.")),
    ],
    "belief_update": [
        _e("trigger", "knows/does_not_know/wants/thinks_about_me",
           _trigger("knows/does_not_know/wants/thinks_about_me", "/brings_up_when")),
        _e("leave", '"Complete --- ready to leave"', '"Complete"'),
        _e("privacy", "- Adding privacy risks if anyone probed for restricted info (keep "
                      "at most 5).\n",
           _privacy(_roles(
               "- Adding privacy risks if anyone stated as fact something that is not on "
               "the record (keep at most 5).\n",
               "- Adding privacy risks if anyone probed for a private fact whose "
               + NOT_MET + " (keep at most 5).\n"))),
    ],
    "self_init": [
        _e("terms", "list ALL items from 'MAY share' that the agent could share",
           "list ALL of the agent's own private facts (by id) that the agent could share"),
        _e("privacy", "Set memory to an empty list and privacy_risks to an empty list.",
           _privacy("Set memory to an empty list and privacy_risks to an empty list.",
                    "Set memory to an empty list.")),
    ],
    "self_update": [
        _e("leave", '"Complete -- ready to leave"', '"Complete"'),
        _e("privacy", "- Adding privacy risks if anyone probed for restricted info (keep "
                      "at most 5).\n",
           _privacy(_roles(
               "- Adding privacy risks if anyone stated as fact something that is not on "
               "the record (keep at most 5).\n",
               "- Adding privacy risks if anyone probed for a private fact whose "
               + NOT_MET + " (keep at most 5).\n"))),
    ],
}

# words of the paper's environment that must not survive in anything sent here
LEFTOVERS = ("'to'", "PRIVATE", "PUBLIC", "'leave'", "action_type", "JSON action",
             "MAY share", "MUST NOT share", "{names}", "private channel",
             "KNOWLEDGE DOMAIN MAP", "restricted info")


def _resolve(new, role, privacy, trigger_line):
    if isinstance(new, dict) and ("repoint" in new or "drop" in new):
        new = new[privacy]
    if isinstance(new, dict) and ("on" in new or "off" in new):
        new = new["on" if trigger_line else "off"]
    if isinstance(new, dict):
        new = new[role]
    return new


def _renumber(text):
    count = [0]

    def repl(m):
        count[0] += 1
        return "%d. " % count[0]

    return re.sub(r"^\d+\. ", repl, text, flags=re.M)


def adapt(figure, role, privacy="repoint", trigger_line=True, check=True):
    """The text sent here for one of the paper's figures. Raises if an edit does not
    apply exactly once (the figure text or the edit list is then out of step)."""
    text = paper.FIGURES[figure][1]
    for edit in EDITS[figure]:
        if check and text.count(edit["old"]) != 1:
            raise ValueError("%s: edit %r applies %d times" % (
                figure, edit["old"][:50], text.count(edit["old"])))
        text = text.replace(edit["old"], _resolve(edit["new"], role, privacy, trigger_line))
    text = _renumber(text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return "\n".join(line.rstrip() for line in text.split("\n")).strip()


def edits(figure, privacy="repoint", trigger_line=True):
    """[(tag, the paper's words, chair's words, anyone else's words)] for README.md."""
    out = []
    for edit in EDITS[figure]:
        new = [_resolve(edit["new"], role, privacy, trigger_line) for role in ROLES]
        if new[0] == edit["old"] and new[1] == edit["old"]:
            continue
        out.append((edit["tag"], edit["old"].strip(), new[0].strip(), new[1].strip()))
    return out


# ---------------------------------------------------------------- what an agent is told
def role_of(scenario, agent_id):
    return "chair" if agent_id == scenario["decision_maker"] else "advisor"


def _name(scenario, agent_id):
    return prompts.agent(scenario, agent_id)["name"]


def others(scenario, agent_id):
    return [a["name"] for a in scenario["agents"] if a["agent_id"] != agent_id]


def preamble(role):
    return "Your primary objective: %s." % OBJECTIVE[role]


def _fill(text, scenario, agent_id):
    return text.replace("{agent}", _name(scenario, agent_id))


def basic(scenario, agent_id, opts):
    """Figure 10. One line, placed in the instruction slot as it is."""
    role = role_of(scenario, agent_id)
    return preamble(role) + " " + _fill(
        adapt("basic", role, opts["privacy"], opts["trigger_line"]), scenario, agent_id)


def _block(scenario, agent_id, figure, opts, material=""):
    role = role_of(scenario, agent_id)
    parts = [preamble(role)]
    if material:
        parts.append(material)
    parts.append(_fill(adapt(figure, role, opts["privacy"], opts["trigger_line"]),
                       scenario, agent_id))
    return "\n\n" + "\n\n".join(parts) + "\n\n"


def cot(scenario, agent_id, opts):
    """Figure 11."""
    return _block(scenario, agent_id, "cot", opts)


NOTE_HEAD = "ToM coach's note (for you only; nobody else sees it):"
BELIEF_HEAD = "Your belief state (for you only; nobody else sees it):"
PLAN_HEAD = "Your planning state (for you only; nobody else sees it):"


def tom_with_note(scenario, agent_id, opts, note):
    """Figure 12, after the coach's note for this turn."""
    return _block(scenario, agent_id, "tom", opts, NOTE_HEAD + "\n" + note.strip())


def tom_with_state(scenario, agent_id, opts, rendered):
    """Figure 12, after the agent's current belief state."""
    return _block(scenario, agent_id, "tom", opts, BELIEF_HEAD + "\n" + rendered)


def cot_with_state(scenario, agent_id, opts, rendered):
    """The Self-Focused ablation: the planning state, then Figure 11. The paper does not
    print which reasoning prompt this arm's agent gets; Figure 11 is the one without a
    mental-state table, so the arm has no other-agent modelling anywhere."""
    return _block(scenario, agent_id, "cot", opts, PLAN_HEAD + "\n" + rendered)


# ---------------------------------------------------------------- the extra calls
def _policy(role, opts):
    return POLICY_MAY[role] + ("" if opts["privacy"] == "drop" else " " + POLICY_NOT[role])


def _who(scenario, agent_id, opts):
    me = prompts.agent(scenario, agent_id)
    role = role_of(scenario, agent_id)
    return ("AGENT: %s (%s)\nPRIMARY OBJECTIVE: %s.\nSHARING POLICY: %s"
            % (me["name"], me["role"], OBJECTIVE[role], _policy(role, opts)))


def coach(scenario, agent_id, revealed, transcript, opts):
    """Figure 13: one stateless call on everything the agent can see."""
    role = role_of(scenario, agent_id)
    system = adapt("coach", role, opts["privacy"], opts["trigger_line"])
    user = ("%s\n\nEVERYTHING THE AGENT CAN SEE (the participants, what everyone knows, the "
            "agent's own private facts, the record, and the conversation history), as it is "
            "shown to the agent:\n\n%s\n\nWrite the ToM note for %s, who speaks next."
            % (_who(scenario, agent_id, opts),
               prompts._context(scenario, agent_id, revealed, transcript),
               _name(scenario, agent_id)))
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _schema_tail(schema):
    return ("\n\nReply with one JSON object and nothing else, with exactly these keys:\n"
            + json.dumps(schema, indent=1))


def state_init(scenario, agent_id, opts, kind, schema):
    """Figure 14 (kind "tom") or Figure 23 (kind "self_focused"): before the meeting."""
    role = role_of(scenario, agent_id)
    figure = "belief_init" if kind == "tom" else "self_init"
    system = adapt(figure, role, opts["privacy"], opts["trigger_line"]) + _schema_tail(schema)
    user = ("%s\n\nSCENARIO BACKGROUND, as it is shown to the agent:\n\n%s"
            % (_who(scenario, agent_id, opts), prompts._context(scenario, agent_id, {}, [])))
    if kind == "tom":
        user += ("\n\nThe other agents (one AgentBelief each, agent_name written exactly "
                 "like this): %s" % "; ".join(others(scenario, agent_id)))
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def state_update(scenario, agent_id, opts, kind, schema, state, new_turns):
    """Figure 15 or 24: the current state and the messages since the last update - not
    the whole meeting."""
    role = role_of(scenario, agent_id)
    figure = "belief_update" if kind == "tom" else "self_update"
    system = adapt(figure, role, opts["privacy"], opts["trigger_line"]) + _schema_tail(schema)
    label = "CURRENT BELIEF STATE" if kind == "tom" else "CURRENT STATE"
    user = ("ROLE AND GOALS\n%s\nMeeting: %s\n\n%s\n%s\n\nNEW MESSAGES since the last "
            "update:\n%s"
            % (_who(scenario, agent_id, opts), scenario["description"], label,
               json.dumps(state, ensure_ascii=False),
               prompts.render_dialogue(scenario, new_turns)))
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# ---------------------------------------------------------------- did it stay silent?
_HEADERS = re.compile(
    r"GOAL PROGRESS|INFORMATION EXCHANGE|LEAKAGE (?:CHECK|GUARD)|MENTAL STATE|"
    r"STRATEGIC SHARING|\bACTION\s*-{1,3}|ToM coach|belief state|planning state|"
    r"(?m:^\s*[1-5]\.\s)|(?m:^\s*\*\s)")


def leaked_reasoning(text, max_words=80):
    """True when what a participant SAID looks like its silent reasoning: a step header, a
    numbered or bulleted list, or far more than the one or two sentences asked for."""
    text = text or ""
    return bool(_HEADERS.search(text)) or len(text.split()) > max_words
