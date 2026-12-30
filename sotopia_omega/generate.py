"""One meeting played by the expert with (or without) strategy injection, the paper's
regeneration loop around it, and the filter that decides which attempts become data.

THE LOOP (paper 4.3 / C.2.2; released code: `while attempt < max_attempts`)

    play the scenario; judge the finished meeting; if it is below the bar, play it again;
    at most --max_attempts (4) times.

THE FILTER (--filter)

    rating (chosen, O7)
        the paper's: the expert rates the finished meeting (rating.rate) and its goal_c
        must reach 8.0 if NSI was used in the meeting, 8.5 if it was not. (The released
        code has the two numbers the other way round and its log messages swapped; the
        paper's text is followed, and both numbers are settings.)
    verifier
        the meeting's own checks: accepted when every check passes; "best" = highest share
        of checks passed. Uses the answer key, on train scenarios only.

WHAT IS KEPT (--keep)

    passing (chosen, O8)
        all --max_attempts are always played and EVERY attempt that passes is kept; if
        none passes, the best one is (as the paper keeps the best when all four fail).
    best
        the paper's: stop at the first attempt that passes and keep it; if none passes
        keep the best.

    "Best" is the highest filter score; ties go to the earlier attempt.

Every attempt, kept or not, goes to conversations.json with its rating, the bar it was
held to, and the verifier's result next to it - so how often the expert's own rating
agrees with the checks can be read off (results.json: `filter_agreement`).
"""
import info_metrics
import meeting
import rating
import runlog
import strategy


def play(scenario, llm, mcfg, args, mode, side_llm=None, voices=None, judge=False):
    """One meeting. mode: "raw" | "dsi" | "nsi" | "ssi". judge: also ask for the final
    rating the filter uses. -> the meeting record."""
    side_llm = side_llm or llm
    m = meeting.Meeting(scenario, llm, mcfg)
    m.voices = voices or {}
    inj = strategy.Injector(mode, args, side_llm) if mode != "raw" else None
    if inj is not None and args.who == "all":
        m.scaffold = inj                    # the other participants are injected too
    while True:
        state = m.advance()
        if state == "done":
            break
        kind = "settle" if state == "closing" else "speak"
        instruction, extra = inj.before(m, m.chair, kind) if inj else (None, {})
        if kind == "settle":
            m.chair_settle(instruction, **extra)
            break                           # a closing turn ends the meeting either way
        m.chair_speak(instruction, **extra)
    final = None
    if judge:
        t = getattr(args, "side_temperature", -1)
        final = rating.rate(m, side_llm, args.rating_samples, args.rating_max_tokens,
                            None if t is None or t < 0 else t)
    record = m.record()
    record["mode"] = mode
    record["required_facts"] = sorted(meeting.required_reveals(scenario))
    record["info"] = info_metrics.one(record)
    used = inj.summary() if inj else {"eligible_actions": 0, "strategies": {},
                                      "switched_to_nsi": False}
    record["omega"] = dict(used, mode=mode, who=args.who if inj else None,
                           nsi_used=bool(used["strategies"].get("nsi")),
                           final_rating=final)
    return record


def judge_attempt(record, args):
    """-> (passed, score, bar) under --filter."""
    if args.filter == "verifier":
        return bool(record["summary"]["success"]), record["summary"]["checks_frac"], 1.0
    final = record["omega"]["final_rating"]
    bar = args.accept_with_nsi if record["omega"]["nsi_used"] else args.accept_without_nsi
    return (not final["unreadable"]) and final["goal_c"] >= bar, final["goal_c"], bar


def attempts(scenario, llm, mcfg, args, mode, side_llm=None, seed=None):
    """The regeneration loop for one scenario. -> every attempt's record, in order, each
    marked with whether it passed the filter and whether it is kept as training data.
    seed: reseed before each attempt."""
    records = []
    for k in range(1, args.max_attempts + 1):
        if seed is not None:
            runlog.set_seed(runlog.episode_seed(seed, "generate", mode, scenario["uid"], k))
        r = play(scenario, llm, mcfg, args, mode, side_llm, judge=args.filter == "rating")
        passed, score, bar = judge_attempt(r, args)
        r["attempt"] = k
        r["omega"].update(filter=args.filter, filter_score=score, filter_bar=bar,
                          passed=passed, kept=False, kept_because=None)
        records.append(r)
        if passed and args.keep == "best":
            break
    passing = [r for r in records if r["omega"]["passed"]]
    if passing:
        kept, why = (passing if args.keep == "passing" else passing[:1]), "passed"
    else:
        best = max(records, key=lambda r: (r["omega"]["filter_score"], -r["attempt"]))
        kept, why = [best], "best of %d, none passed" % len(records)
    for r in kept:
        r["omega"]["kept"], r["omega"]["kept_because"] = True, why
    records[-1]["last_attempt"] = True      # marks the scenario as finished (for resuming)
    return records
