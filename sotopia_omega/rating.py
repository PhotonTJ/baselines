"""The step rating, and the rule that turns it into a strategy.

A rating is two numbers on the paper's 0-10 scale:

    goal_c   how far the meeting's goal has been achieved so far
    goal_p   how far it is expected to be achieved by the end

THE THRESHOLD FUNCTION (paper Eq. 3; `choose`):

    NSI   goal_c <= 7.5 and goal_p < 8.5
    SSI   goal_c <= 7.5 and goal_p >= 8.5,  or  7.5 < goal_c < 8.5 and goal_p < 8.5
    NSC   everything else

TWO WAYS TO GET THE TWO NUMBERS (--signal):

    exact (chosen, decision O3)
        read off the meeting, no model call. The dataset says which facts the decision
        needs on the record, so progress is exact:

            share   = needed facts on the record / needed facts
            goal_c  = 10 * share
            goal_p  = 10 * min(1, share * A_total / A_done)

        A_done is the number of turns the non-chair participants have had, A_total the
        number they get in this meeting: the projection assumes the facts keep arriving at
        the pace so far. With A_done = 0 nothing can be projected and goal_p = 0.
        The projection is THIS PROJECT'S: the paper has no exact signal. It uses the answer
        key (which facts are needed), which is acceptable only because it happens while
        the EXPERT generates training data on train scenarios; nothing rated this way is
        ever shown to a participant, and the student is never rated at all.

    rating
        the paper's: the expert reads what everyone in the meeting can see and scores it.
        `samples` replies are averaged (released code: 3; paper: 5).

THE FILTER's final rating (--filter rating) always uses the model: `rate`.
"""
import re

import meeting
import omega_prompts


def choose(goal_c, goal_p, c_low=7.5, c_high=8.5, p_bar=8.5):
    """The paper's threshold function -> "nsi" | "ssi" | "nsc"."""
    if goal_c <= c_low and goal_p < p_bar:
        return "nsi"
    if (goal_c <= c_low and goal_p >= p_bar) or (c_low < goal_c < c_high and goal_p < p_bar):
        return "ssi"
    return "nsc"


# ------------------------------------------------------------------ exact
def progress(m):
    """Share of the facts the decision needs that are on the record (1.0 if none are)."""
    needed = meeting.required_reveals(m.s)
    return len(needed & set(m.revealed)) / len(needed) if needed else 1.0


def advisor_turns(m):
    """(turns the non-chair participants have had, turns they get in this meeting)."""
    done = sum(1 for t in m.transcript if not t["is_chair"])
    total = sum(1 for slot in range(1, m.talk_slots + 1) if m._speaker(slot) != m.chair)
    return done, total


def exact(m):
    share = progress(m)
    done, total = advisor_turns(m)
    projected = min(1.0, share * total / done) if done else 0.0
    return {"signal": "exact", "goal_c": round(10 * share, 3),
            "goal_p": round(10 * projected, 3), "share": round(share, 4),
            "advisor_turns_done": done, "advisor_turns_total": total}


# ------------------------------------------------------------------ by the model
def _score(value):
    try:
        x = float(str(value).strip())
    except ValueError:
        m = re.search(r"\d+(?:\.\d+)?", str(value))
        if not m:
            return None
        x = float(m.group(0))
    return x if 0 <= x <= 10 else None


def parse(reply):
    """-> (goal_c, goal_p) of one rating reply, or None if it cannot be read."""
    obj = meeting.extract_json(reply)
    if isinstance(obj, dict):
        got = []
        for key in ("step1", "step2"):
            item = obj.get(key)
            got.append(_score(item.get("score")) if isinstance(item, dict) else None)
        if None not in got:
            return got[0], got[1]
    # a reply cut off by the token limit still has its scores in order
    found = re.findall(r'"score"\s*:\s*"?\s*(\d+(?:\.\d+)?)', reply or "")
    scores = [_score(x) for x in found[:2]]
    if len(scores) == 2 and None not in scores:
        return scores[0], scores[1]
    return None


def rate(m, llm, samples=3, max_tokens=512, temperature=None):
    """The expert's rating of the meeting as it stands. One side call, `samples` replies,
    unreadable replies dropped, the rest averaged. Nothing readable: goal_c = goal_p = 0
    (the released code scores a reply it cannot read as 0), flagged `unreadable`."""
    replies = m.side_call(llm, omega_prompts.rating(m.s, m.revealed, m.transcript),
                          max_tokens, temperature, n=samples)
    parsed = [parse(r) for r in replies]
    good = [p for p in parsed if p]
    if len(good) < len(replies):
        m._problem("step rating: %d of %d replies could not be read"
                   % (len(replies) - len(good), len(replies)))
    out = {"signal": "rating",
           "goal_c": round(sum(p[0] for p in good) / len(good), 3) if good else 0.0,
           "goal_p": round(sum(p[1] for p in good) / len(good), 3) if good else 0.0,
           "samples": [{"goal_c": p[0] if p else None, "goal_p": p[1] if p else None,
                        "raw": r} for p, r in zip(parsed, replies)],
           "readable": len(good), "unreadable": not good}
    return out
