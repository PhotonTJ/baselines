"""One plain meeting with the steered participants (decision D1: the chair) getting a
prefix, and the rewards of its actions.

A STEP of the RL problem is one action of a steered participant: for the chair the
opening, its second turn when the meeting has room for one, and the settlement (decision
D3; a settlement that could not be read and is tried again is a step of its own).

THE REWARD (decision D2)
    pass_rate   (the paper's form: one score of the finished dialogue) the last step of the
                meeting gets the share of the scenario's checks the settlement passes; every
                earlier step gets 0.
    shaped      on top of that, every step gets the share of the needed facts that went on
                the record between it and the participant's next step.

The checks and the needed facts are used here, on TRAIN meetings, to score what happened -
as the paper's judge scores its dialogues. They never reach a prompt or the planner.
"""
import info_metrics
import meeting
import prompts
import steering

REWARDS = ("pass_rate", "shaped")


def play(scenario, steerer, mcfg, planner=None, which="rl", temperature=None, noise=None):
    """planner None: the plain meeting. which: "clone" (stage 1's action) or "rl".
    temperature: the steered participants' (None = the meeting's sampling). noise(dim) ->
    exploration noise added to the action. -> (record, trace): trace has one entry per
    steered participant's call, with the state and the actions as tensors."""
    m = meeting.Meeting(scenario, steerer, mcfg)
    voices = {}
    if planner is not None:
        ids = [a["agent_id"] for a in scenario["agents"]] \
            if planner.meta["steer"] == "all" else [scenario["decision_maker"]]
        for i in ids:
            voices[i] = steering.SteeredVoice(steerer, planner, which, noise, i)
            m.voices[i] = {"llm": voices[i], "temperature": temperature}
    while True:
        state = m.advance()
        if state == "done":
            break
        if state == "closing":
            m.chair_settle()
            break
        m.chair_speak()
    record = m.record()
    record["required_facts"] = sorted(meeting.required_reveals(scenario))
    record["info"] = info_metrics.one(record)

    trace, seen = [], {i: 0 for i in voices}
    for turn in record["transcript"]:
        if turn["speaker"] not in voices:
            continue
        e = voices[turn["speaker"]].trace[seen[turn["speaker"]]]
        seen[turn["speaker"]] += 1
        e["t"] = turn["t"]
        trace.append(e)
        turn["dat"] = {"steered": e["steered"]}
        if e["steered"]:
            turn["dat"].update(
                action_norm=round(float(e["action"].norm()), 4),
                shift_from_clone=round(float((e["action"] - e["clone"]).norm()), 4),
                action=[round(x, 4) for x in e["action"].tolist()])
    if any(seen[i] != len(v.trace) for i, v in voices.items()):
        raise RuntimeError("%s: calls and turns of a steered participant do not line up"
                           % scenario["uid"])
    return record, trace


def own_utterances(scenario, record, steer="chair", settlement=True):
    """What stage 1 clones: every turn of the participants that will be steered, with the
    prompt it answered (rebuilt from the record; selftest.py checks it is the prompt the
    meeting sent) and the model's reply word for word."""
    out, revealed, said = [], {}, []
    chair = scenario["decision_maker"]
    for turn in record["transcript"]:
        is_chair = turn["speaker"] == chair
        settle = turn["kind"] != "say"
        if (is_chair or steer == "all") and (settlement or not settle):
            if settle:
                messages = prompts.chair_settle(scenario, revealed, said)
            elif is_chair:
                messages = prompts.chair_turn(scenario, revealed, said)
            else:
                messages = prompts.advisor_turn(
                    scenario, turn["speaker"], revealed, said,
                    max_reveals=record["max_reveals_per_turn"])
            out.append({"uid": record["uid"], "t": turn["t"], "speaker": turn["speaker"],
                        "kind": "settle" if settle else "say" if is_chair else "advisor",
                        "messages": messages, "reply": turn["raw"]})
        for fid in turn["reveal"]:
            revealed[fid] = turn["t"]
        said.append(turn)
    return out


def transitions(record, trace, reward="pass_rate"):
    """The steps of one meeting, per steered participant, in order:
    [{"speaker", "t", "r", "next": index into this list or None, + the trace entry}]."""
    steps = [dict(e) for e in trace if e["steered"]]
    needed = set(record["required_facts"])
    by_speaker = {}
    for i, e in enumerate(steps):
        by_speaker.setdefault(e["speaker"], []).append(i)
    for idx in by_speaker.values():
        for k, i in enumerate(idx):
            last = k == len(idx) - 1
            steps[i]["next"] = None if last else idx[k + 1]
            steps[i]["r"] = record["summary"]["checks_frac"] if last else 0.0
            if reward == "shaped" and needed:
                upto = 10 ** 6 if last else steps[idx[k + 1]]["t"]
                got = sum(steps[i]["t"] <= record["revealed"].get(f, -1) < upto
                          for f in needed)
                steps[i]["r"] += got / len(needed)
    return steps
