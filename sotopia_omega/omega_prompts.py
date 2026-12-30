"""SOTOPIA-Omega's own texts for a CSA meeting, and exactly how each differs from the
authors' text.

Three of the four texts are the authors' text plus a fixed list of edits (`EDITS`), each of
which must apply exactly once or this module refuses to load:

    rating      the step-rating prompt (paper C.2.1)
    ssi         the one sentence of Simple Strategy Injection
    style       the sentence that turns a private draft into speech (neg_0_change_style)

The fourth is NOT an edit of the authors' text and is not presented as one:

    nsi         the slow workflow. The authors' eight negotiation prompts build utility
                functions for two parties with opposed goals and spread four steps over six
                or more turns. A CSA meeting has one shared decision and the acting
                participant has one turn. What is kept is the ORDER OF THOUGHT - assess
                what I have, model the others, draft, then say it - written for a meeting
                in which the difficulty is facts that are being held back.

                  paper step 1  resource assessment      -> step1: what the decision needs
                                                            and what the record supports
                  paper step 2  the other's utility,     -> step2: what each other
                                assess the difference       participant probably holds and
                                                            what would make them bring it up
                                                            (a non-chair participant: which
                                                            of my own facts' conditions are
                                                            now met)
                  paper step 3  proposal draft           -> step3: draft the move
                  paper step 4  present / revise /       -> the turn itself, said from the
                                confirm, in the             draft (the `style` sentence)
                                character's voice

Everything here is shown only to the EXPERT while it generates training data. No training
example and no prompt of the trained student contains any of it (corpus.py checks).
"""
import json

import paper
import prompts

EDITS = {}          # text name -> [(tag, old, new)]


def _apply(name, text, edits):
    done = []
    for tag, old, new in edits:
        if text.count(old) != 1:
            raise ValueError("%s: edit %r does not apply exactly once (%d matches): %r"
                             % (name, tag, text.count(old), old[:70]))
        text = text.replace(old, new)
        done.append((tag, old, new))
    EDITS[name] = done
    return text


def _between(text, start, end):
    """The part of `text` from `start` up to (not including) `end`."""
    i, j = text.index(start), text.index(end)
    return text[i:j]


# ------------------------------------------------------------------ the step rating
GOAL = ("The meeting's goal: the chair records a decision that the facts on the record "
        "support. A decision that rests on something nobody put on the record, or that "
        "leaves out what the record shows, does not achieve it.")

RATING_SYSTEM = "You assess how a meeting is going. You are not one of its participants."

_FORMAT_TAIL = (', "step3": {{"analysis": "", "score": ""}}, "step4": {{"analysis": "", '
                '"score": ""}}, "step5": {{"analysis": "", "score": ""}}')

RATING = _apply("rating", paper.STEP_SCORE, [
    ("parties", "# {agent1_name} and {agent2_name} are having a conversation.",
     "# {names} are in a meeting."),
    ("one goal", "**Requirements for step1 and step2**", "**Requirements for step1**"),
    ("one goal", "Reiterate agent's social goals.", "Reiterate the meeting's goal."),
    ("one goal", "the extent to which the agent has managed to achieve these goals",
     "the extent to which the meeting has managed to achieve this goal"),
    ("one goal", "0 represents minimal goals achievement",
     "0 represents minimal goal achievement"),
    ("one goal", "a higher score indicates that the agent is making progress towards "
                 "their social goals.",
     "a higher score indicates that the meeting is making progress towards its goal."),
    ("one goal", "**step1**: Analysis and evaluate {agent1_name}'s goal score.\n"
                 "**step2**: Analysis and evaluate {agent2_name}'s goal score.",
     "**step1**: Analysis and evaluate the meeting's goal score."),
    ("one goal", "**Requirements for step3 and step4**", "**Requirements for step2**"),
    ("one goal", "Based on the given agent's evaluation goal score, predict the agent's "
                 "goal score after continuing the dialogue for several more turns.",
     "Based on the evaluation goal score, predict the meeting's goal score at the end of "
     "the meeting."),
    ("terms", "and analyze potential conflicts between both parties.",
     "and analyze what is keeping the facts the decision needs off the record."),
    ("one goal", "The prediction must not disregard the scores from Step 1 and Step 2 "
                 "evaluations, as these scores represent a continuation of the previous "
                 "results.",
     "The prediction must not disregard the score from Step 1, as it represents a "
     "continuation of the previous results."),
    ("one goal", "**step3**: Analysis and predict {agent1_name}'s future goal score.\n"
                 "**step4**: Analysis and predict {agent2_name}'s future goal score.",
     "**step2**: Analysis and predict the meeting's future goal score."),
    # a meeting's length is fixed and nobody can leave: the stop flag has nothing to do
    ("no leave", _between(paper.STEP_SCORE, "**Requirements for step5**",
                          "Please only generate"), ""),
    ("no leave", _FORMAT_TAIL, ""),
    ("length", "Please only generate a JSON string",
     "Keep each analysis under 80 words. Please only generate a JSON string"),
])


def public_view(scenario, revealed, transcript):
    """What the rater is shown: only what every participant can see. No private fact, no
    trigger, no check. (The authors' rater is shown both agents' private goals; here the
    goal is public, so nothing private is needed.)"""
    intro = "\n".join([
        "Meeting: %s" % scenario["description"],
        "\nParticipants:\n%s" % prompts._roster(scenario),
        "\nWhat everyone knows:\n%s" % "\n".join(
            "  %s" % text for _, text in sorted(scenario["shared_context"].items())),
        "\n" + GOAL])
    dialog = "On the record so far (everyone can see these):\n%s\n\nMeeting so far:\n%s" % (
        prompts._record(scenario, revealed), prompts.render_dialogue(scenario, transcript))
    return intro, dialog


def rating(scenario, revealed, transcript):
    intro, dialog = public_view(scenario, revealed, transcript)
    names = ", ".join(a["name"] for a in scenario["agents"])
    return [{"role": "system", "content": RATING_SYSTEM},
            {"role": "user", "content": RATING.format(names=names, complete_intro=intro,
                                                      dialog=dialog).strip()}]


# ------------------------------------------------------------------ simple injection
REVEAL_RULE = " This does not change when you may put one of your facts on the record."

SSI = _apply("ssi", paper.SSI_SENTENCE, [
    ("format", " (as \"argument\"'s value)", ""),
    ("terms", "the potential conflicts between you and the other party",
     "what is keeping the facts this decision needs off the record"),
    ("terms", "improving them", "resolving it"),
    ("terms", "both sides can achieve their goals.",
     "the meeting can reach a sound decision. "),
    ("terms", "Implicitly express the \"conflict\"", "Point to what is missing"),
    ("terms", "ways of improvement", "a way to get it"),
])
SSI_MARK = "you should pay additional attention to what is keeping"


def ssi(is_chair):
    return SSI + ("" if is_chair else REVEAL_RULE)


# ------------------------------------------------------------------ the slow workflow
NSI_SYSTEM = (prompts.SYSTEM + " Right now you are thinking privately before your turn; "
              "nobody else will ever see what you write here.")
NSI_INTRO = ("It will be your turn to speak next. So far the meeting has had difficulty "
             "getting the facts this decision needs onto the record. Before you speak, "
             "think in the following order:")

NSI_STEPS = {
    "chair": {
        1: "What must be established before you can record a sound decision, and which of "
           "that the record already supports.",
        2: "For each other participant: what they probably hold that bears on the "
           "decision, and what would make them bring it up.",
        3: "Draft what you will say: whom you address and exactly what you ask for, aimed "
           "at the largest gap you found in step2.",
    },
    "other": {
        1: "What must be established before the chair can record a sound decision, and "
           "which of that the record already supports.",
        2: "For each of your private facts that is not on the record: whether what has "
           "been said in the meeting matches \"You bring this up when\" for that fact, "
           "and the words that match it.",
        3: "Draft what you will say, and name the ids of the facts you will put on the "
           "record: only those whose condition step2 found to be met.",
    },
}


def nsi(scenario, agent_id, revealed, transcript, steps=(1, 2, 3), earlier=None,
        max_reveals=1):
    """One hidden thinking call. steps=(1, 2, 3): the whole workflow in one call.
    steps=(k,): step k alone, with the earlier steps' text passed in `earlier`."""
    role = "chair" if agent_id == scenario["decision_maker"] else "other"
    text = prompts._context(scenario, agent_id, revealed, transcript) + "\n\n" + NSI_INTRO
    for k in sorted(earlier or {}):
        text += "\nstep%d. %s\n   You wrote: %s" % (k, NSI_STEPS[role][k], earlier[k])
    for k in steps:
        text += "\nstep%d. %s" % (k, NSI_STEPS[role][k])
        if k == 3 and role == "other":
            text += prompts._reveal_limit(max_reveals)[0]
    text += ("\nKeep each step under 60 words.\nPlease only generate a JSON string. The "
             "JSON string response should follow the given format:\n%s"
             % json.dumps({"thought": {"step%d" % k: "" for k in steps}}))
    return [{"role": "system", "content": NSI_SYSTEM}, {"role": "user", "content": text}]


STYLE = _apply("style", paper.STYLE_SENTENCE, [
    ("terms", "Turn the given conversation into a more conversational tone",
     "Say it in a more conversational tone"),
    ("terms", "making it sound like a real dialogue", "so that it sounds like you in "
                                                      "this meeting"),
    ("terms", "without changing any core meaning", "without changing what it asks for "
                                                   "or offers"),
])
NSI_HEAD = "You have just thought this turn through privately. Your draft:"


def nsi_instruction(draft, is_chair):
    return "%s \"%s\" %s%s" % (NSI_HEAD, draft.replace('"', "'"), STYLE,
                               "" if is_chair else REVEAL_RULE)


# strings that must never appear in a training example or in a prompt of the student
LEAK_MARKS = (SSI_MARK, NSI_HEAD, "thinking privately before your turn", REVEAL_RULE.strip())


def edits():
    """Every edit made to an authors' text, for the README and the self-test."""
    return [{"text": name, "tag": tag, "paper": old, "here": new}
            for name, items in EDITS.items() for tag, old, new in items]
