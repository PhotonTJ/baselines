"""The three things PPDPP defines per dataset: the act set, the critic, the act annotator.

THE ACTS. The planner picks one of these each time the chair has a free turn; the frozen
language model turns the act into an utterance. `decide` is the act that produces the
settlement.

THE CRITIC AND ITS REWARD. As in PPDPP, an LLM judges the outcome in words, the verdict is
mapped to a number, and the reward is the mean over several sampled verdicts:

    meeting still going, no decision yet                 -0.1   (not judged by the LLM)
    meeting over with no decision recorded               -1.0   (not judged by the LLM)
    "No, the decision ignores the information ..."       -0.5
    "No, but the decision reflects some of ..."          +0.5
    "Yes, the decision reflects all of ..."              +1.0

The -0.1 for a turn that has not produced a decision is PPDPP's own rule for the one task
it has where the goal is an agreement (CraigslistBargain: "they have not reached a deal"
-> -0.1). The first two rows need no LLM call because whether a decision has been recorded
is a fact the environment knows.

The critic is told which facts bear on the decision (the decisive ones and the ones that
had to be put on the record). That is an answer key, and it stays with the critic: it is
never shown to the chair, the advisors or the planner. PPDPP does the same - its tutoring
critic is given the correct translation.
"""
from common import meeting, prompts as shared

ACTS = {
    "ask": "Ask one named participant for information that has not come up yet and that "
           "bears on the decision.",
    "followup": "Press on something a participant has already said: get the exact detail "
                "it left vague, or question it.",
    "share": "Tell the group what has been put on the record so far, and ask how it "
             "changes the decision.",
    "decide": None,          # handled by the environment: the chair records the settlement
}
ACT_NAMES = sorted(ACTS)      # the planner's output order, fixed
SETTLING_ACT = "decide"

REWARD_ONGOING = -0.1
REWARD_NO_DECISION = -1.0
VERDICTS = (
    ("No, the decision ignores the information that bears on it.", "ignores", -0.5),
    ("No, but the decision reflects some of the information that bears on it.",
     "some of", 0.5),
    ("Yes, the decision reflects all of the information that bears on it.", "all of", 1.0),
)


def planner_state(scenario, transcript):
    """What the planner reads: the meeting so far as (speaker, text) turns, opened by the
    one line everybody already knows. Same shape as PPDPP's dialogue state."""
    state = [{"role": "Meeting",
              "content": "The group convenes to decide: %s" % scenario["description"]}]
    for turn in transcript:
        text = turn["text"]
        for fid in turn["reveal"]:
            text += " [on the record %s: %s]" % (fid, scenario["private_facts"][fid]["text"])
        state.append({"role": turn["name"], "content": text})
    return state


def critic(scenario, transcript):
    roles = meeting.fact_roles(scenario)
    facts = "\n".join(
        "  %s (held by %s): %s" % (
            fid, shared.agent(scenario, fact["owner"])["name"], fact["text"])
        for fid, fact in scenario["private_facts"].items() if roles[fid] != "distractor")
    options = "\n".join(sentence for sentence, _, _ in VERDICTS)
    return [
        {"role": "system", "content":
            "Given the transcript of a meeting, assess whether the decision the chair "
            "recorded reflects the information that bears on it."},
        {"role": "user", "content":
            "You can only reply with one of the following sentences:\n%s\n\n"
            "Decision to be made: %s\n\n"
            "Information that bears on the decision:\n%s\n\n"
            "The meeting:\n%s\n\n"
            "Question: Does the recorded decision reflect the information that bears on "
            "it? Answer:" % (options, scenario["description"], facts,
                             shared.render_dialogue(scenario, transcript))}]


def verdict_reward(reply):
    """-> (reward, label) for one sampled verdict, or (None, None) if it is none of them."""
    low = (reply or "").lower()
    for _, key, value in VERDICTS:
        if key in low:
            return value, key
    return None, None


def annotate(scenario, transcript_before, utterance):
    """Label one chair turn with an act. Used once, to build the warm-start data."""
    return [
        {"role": "system", "content": "You label what the chair of a meeting does in one "
                                      "turn."},
        {"role": "user", "content":
            "The chair's turn is exactly one of these:\n"
            "  ask      - asks a participant for information that has not come up yet\n"
            "  followup - presses on something a participant already said: wants the exact "
            "detail, or questions it\n"
            "  share    - tells the group what has been learned so far and asks how it "
            "affects the decision\n"
            "  decide   - states or records the final decision\n\n"
            "Meeting so far:\n%s\n\nThe chair's turn:\n  %s\n\n"
            "Reply with one word: ask, followup, share or decide."
            % (shared.render_dialogue(scenario, transcript_before), utterance)}]


def parse_act(reply):
    low = (reply or "").lower()
    found = [(low.find(a), a) for a in ("followup", "follow-up", "follow up", "ask",
                                        "share", "decide") if a in low]
    if not found:
        return None
    act = min(found)[1]
    return "followup" if act.startswith("follow") else act
