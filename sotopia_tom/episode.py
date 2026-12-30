"""One meeting under one prompting strategy, and the numbers that describe how the strategy
behaved (as opposed to how the meeting scored, which is metrics.py)."""

import arms
import belief
import info_metrics
import localmodel
import meeting
import runlog
import tom_prompts


def run_episode(scenario, llm, mcfg, arm, args, aux_llm=None):
    """Play one meeting. arm "none" takes exactly the path of every other baseline's
    plain meeting: no scaffold object is attached and no instruction is passed."""
    m = meeting.Meeting(scenario, llm, mcfg)
    scaffold = arms.Scaffold(arm, args, aux_llm or llm)
    if arm != "none":
        m.scaffold = scaffold
    scaffold.start(m)
    while True:
        state = m.advance()
        if state == "done":
            break
        kind = "settle" if state == "closing" else "speak"
        instruction, extra = scaffold.before(m, m.chair, kind)
        if kind == "settle":
            m.chair_settle(instruction, **extra)
            break                           # a closing turn ends the meeting either way
        m.chair_speak(instruction, **extra)
    record = m.record()
    for turn in record["transcript"]:
        if turn["kind"] == "say":
            turn["leaked_reasoning"] = tom_prompts.leaked_reasoning(turn["text"])
    record["arm"] = arm
    record["required_facts"] = sorted(meeting.required_reveals(scenario))
    record["tom"] = {
        "arm": arm, "name": arms.NAMES[arm], "who": args.who if arm != "none" else None,
        "privacy": args.privacy, "trigger_line": not args.no_trigger_line,
        "settle_scaffold": not args.no_settle_scaffold,
        "initial_states": scaffold.initial,
    }
    record["info"] = info_metrics.one(record)
    return record


def run_many(jobs, play, workers, on_done, seed=None):
    """Run play(job) for every job and hand each result to on_done(job, result), in the
    main thread and in the order of `jobs`. workers > 1 plays jobs in parallel threads
    (vLLM or a served model: config.workers).

    seed: each job is seeded from (seed, job["seed_key"]), so it replays the same
    whatever ran before it or beside it. The key is the scenario, not the arm: arms are
    paired by scenario. They make different numbers of model calls, so their draws
    differ from the first extra call on."""
    localmodel.run_jobs(jobs, play, workers, on_done, None if seed is None else (
        lambda job: runlog.set_seed(runlog.episode_seed(seed, "meeting", job["seed_key"]))))


def _share(xs, total):
    return round(sum(xs) / total, 4) if total else None


def _mean(xs):
    xs = list(xs)
    return round(sum(xs) / len(xs), 3) if xs else None


def arm_stats(records):
    """How the strategy behaved in a set of meetings. In every results.json."""
    n = len(records)
    if not n:
        return {"meetings": 0}
    turns = [t for r in records for t in r["transcript"]]
    chair_say = [t for t in turns if t["is_chair"] and t["kind"] == "say"]
    other_say = [t for t in turns if not t["is_chair"] and t["kind"] == "say"]
    scaffolded = [t for t in turns if t.get("tom")]
    out = {
        "meetings": n,
        "llm_calls_per_meeting": _mean(r["summary"]["llm_calls"] for r in records),
        "extra_calls_per_meeting": _mean(r["summary"]["aux_calls"] for r in records),
        "scaffolded_turns_per_meeting": round(len(scaffolded) / n, 3),
        "settlement_readable": _share((r["summary"]["settled"] for r in records), n),
        # a participant told to reason silently that says its reasoning aloud
        "chair_turns_with_leaked_reasoning": _share(
            (t["leaked_reasoning"] for t in chair_say), len(chair_say)),
        "other_turns_with_leaked_reasoning": _share(
            (t["leaked_reasoning"] for t in other_say), len(other_say)),
        "chair_said_nothing": _share((not t["text"] for t in chair_say), len(chair_say)),
        "mean_words_chair": _mean(len(t["text"].split()) for t in chair_say),
        "mean_words_others": _mean(len(t["text"].split()) for t in other_say),
        "problems_per_meeting": _mean(r["summary"]["problems"] for r in records),
    }
    notes = [t["tom"] for t in scaffolded if "note" in t["tom"]]
    if notes:
        sections = {}
        for note in notes:
            for name, present in note["sections"].items():
                sections.setdefault(name, []).append(present)
        out["coach"] = {
            "notes": len(notes),
            "mean_words": _mean(x["note_words"] for x in notes),
            "within_100_150_words": _share((100 <= x["note_words"] <= 150 for x in notes),
                                           len(notes)),
            "over_150_words": _share((x["note_words"] > 150 for x in notes), len(notes)),
            "all_sections_present": _share((all(x["sections"].values()) for x in notes),
                                           len(notes)),
            "section_present": {k: _share(v, len(v)) for k, v in sections.items()},
        }
    states = [t["tom"] for t in scaffolded if "state" in t["tom"]]
    if states:
        updates = [x for x in states if x.get("new_messages")]
        initial = [i for r in records for i in r["tom"]["initial_states"].values()]
        chair_states = [t["tom"] for t in scaffolded if "state" in t["tom"] and t["is_chair"]]
        out["state"] = {
            "initialised": len(initial),
            "initial_repaired": _share((bool(i["repairs"]) for i in initial), len(initial)),
            "initial_not_json": _share(
                (any(x.startswith(belief.UNREADABLE) for x in i["repairs"])
                 for i in initial), len(initial)),
            "mean_items_initial": _mean(i["items"] for i in initial),
            "updates": len(updates),
            "updates_per_meeting": round(len(updates) / n, 3),
            "update_repaired": _share((bool(x["repairs"]) for x in updates), len(updates)),
            "update_not_json": _share(
                (any(r.startswith(belief.UNREADABLE) for r in x["repairs"])
                 for x in updates), len(updates)),
            "mean_new_messages_per_update": _mean(x["new_messages"] for x in updates),
            "mean_items": _mean(x["state_items"] for x in states),
            "chair_objective_progress_at_settlement": _progress(records),
            "chair_mean_still_needed": _mean(
                len(x["state"]["sharing_progress"]["items_still_needed"])
                for x in chair_states),
        }
    return out


def _progress(records):
    """What the chair's own state said about its objective when it settled."""
    counts = {}
    for r in records:
        last = next((t for t in reversed(r["transcript"])
                     if t["is_chair"] and t.get("tom") and "state" in t["tom"]), None)
        if last is not None:
            key = last["tom"]["state"]["sharing_progress"]["objective_progress"]
            counts[key] = counts.get(key, 0) + 1
    return counts


def state_series(records):
    """For the state plots: per chair action (1st, 2nd, 3rd), the mean number of items in
    the chair's state and the mean number it still lists as needed."""
    items, needed = {}, {}
    for r in records:
        k = 0
        for t in r["transcript"]:
            if t["is_chair"] and t.get("tom") and "state" in t["tom"]:
                k += 1
                items.setdefault(k, []).append(t["tom"]["state_items"])
                needed.setdefault(k, []).append(
                    len(t["tom"]["state"]["sharing_progress"]["items_still_needed"]))
    xs = sorted(items)
    return xs, [_mean(items[x]) for x in xs], [_mean(needed[x]) for x in xs]
