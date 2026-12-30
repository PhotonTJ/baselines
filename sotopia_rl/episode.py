"""One plain meeting: the shared turn protocol, no instruction, no extra call. Used to
generate the episodes (step 1) and to play every row (steps 2-4)."""
import info_metrics
import meeting


def play(scenario, llm, mcfg, voices=None):
    """-> the meeting record, with the facts it needed and its information metrics."""
    m = meeting.Meeting(scenario, llm, mcfg)
    m.voices = voices or {}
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
    return record
