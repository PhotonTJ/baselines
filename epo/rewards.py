"""From a judged meeting to the weight on each strategy. No model, no torch.

THE AUTHORS' RULE (LLaMA-Factory/data/utils/preprocessing.py in their release, which is
more specific than the paper's Eq. 4-5):

    reward   r_t = 1      if the PRM named strategy t as critical
             r_T = score  for the LAST strategy when the PRM did not name it
                          (score = the meeting's result, 0..1)
             r_t = 0      otherwise
    return   R_t = r_t + gamma * R_{t+1}                      (gamma = 0.99)
    weight   A_t = R_t / max|R| over the strategies of the same meeting

Three things about it do not survive meetings with only 2-3 strategies, and each has a
switch here. The defaults are the fixed versions; the authors' rule is
`judge_reward="one", baseline="none", norm="trajectory"`.

  judge_reward   "one"    a named strategy earns 1, even in a meeting that failed.
                 "score"  a named strategy earns the meeting's score. The judge still
                          decides WHICH strategies get the credit; the outcome decides
                          HOW MUCH there is. A failed meeting rewards nothing.   [default]

  baseline       "none"      weights are never negative: the strategist is only ever
                             pushed towards what it already wrote.
                 "scenario"  subtract the mean return of the same scenario's other
                             rollouts (same strategy position). A rollout that did worse
                             than its siblings gets negative weights: its strategies are
                             made LESS likely. This is REINFORCE with a baseline, and it
                             removes how hard the scenario is from the signal. [default]
                 "dataset"   subtract the mean return over all meetings instead (for
                             when there is one rollout per scenario).

  norm           "trajectory"  divide by the largest |value| inside the meeting. A 20%
                               meeting and a 90% meeting then get the same weights.
                 "dataset"     divide by the largest |value| of the whole set. [default]
"""
import collections
import re

import meeting

NORMS = ("dataset", "trajectory")
JUDGE_REWARDS = ("score", "one")
BASELINES = ("scenario", "dataset", "none")
AUTHORS = {"judge_reward": "one", "baseline": "none", "norm": "trajectory"}


def parse_indexes(reply, n):
    """The PRM's reply -> (indexes in 1..n, parsed_ok, how many listed indexes were
    out of range or repeated)."""
    obj = meeting.extract_json(reply)
    raw = None
    if isinstance(obj, dict) and "indexes" in obj:
        raw = obj["indexes"]
    else:                                   # a reply cut off inside "reasoning"
        m = re.search(r'"indexes"\s*:\s*\[([^\]]*)', reply or "")
        if m:
            raw = re.findall(r"-?\d+", m.group(1))
    if raw is None:
        return [], False, 0
    if not isinstance(raw, (list, tuple)):
        raw = [raw]
    out, dropped = [], 0
    for x in raw:
        try:
            if isinstance(x, bool) or (isinstance(x, float) and x != int(x)):
                raise ValueError
            i = int(x)
        except (TypeError, ValueError):
            dropped += 1
            continue
        if 1 <= i <= n and i not in out:
            out.append(i)
        else:
            dropped += 1
    return sorted(out), True, dropped


def rewards(n, critical, score, judge_reward="one"):
    """critical: 1-based indexes named by the PRM. score: 0..1."""
    if judge_reward not in JUDGE_REWARDS:
        raise ValueError("judge_reward must be one of %s" % (JUDGE_REWARDS,))
    named = 1.0 if judge_reward == "one" else float(score)
    r = [0.0] * n
    for i in critical:
        r[i - 1] = named
    if n and n not in critical:
        r[n - 1] = float(score)
    return r


def discounted(r, gamma):
    out, running = [0.0] * len(r), 0.0
    for t in reversed(range(len(r))):
        running = r[t] + gamma * running
        out[t] = running
    return out


def baselines(all_returns, groups, mode):
    """One baseline per return. groups: the scenario of each meeting.

    "scenario": the mean return at the same strategy position over the rollouts of the
    same scenario. A scenario with a single rollout has nothing to be compared with: its
    baseline is its own return, so its weights come out 0 (counted by the caller)."""
    if mode not in BASELINES:
        raise ValueError("baseline must be one of %s" % (BASELINES,))
    if mode == "none":
        return [[0.0] * len(rets) for rets in all_returns]
    total, count = collections.defaultdict(float), collections.defaultdict(int)
    for rets, group in zip(all_returns, groups):
        for pos, x in enumerate(rets):
            key = (group if mode == "scenario" else None, pos)
            total[key] += x
            count[key] += 1
    return [[total[(group if mode == "scenario" else None, pos)]
             / count[(group if mode == "scenario" else None, pos)]
             for pos in range(len(rets))] for rets, group in zip(all_returns, groups)]


def advantages(all_returns, norm, base=None):
    """all_returns: one list of returns per meeting; base: the baselines (same shape) or
    None -> one list of weights per meeting, each in [-1, 1]."""
    if norm not in NORMS:
        raise ValueError("advantage_norm must be one of %s" % (NORMS,))
    if base is not None:
        all_returns = [[x - b for x, b in zip(rets, bs)]
                       for rets, bs in zip(all_returns, base)]
    if norm == "trajectory":
        out = []
        for rets in all_returns:
            top = max((abs(x) for x in rets), default=0.0)
            out.append([x / top if top else 0.0 for x in rets])
        return out
    top = max((abs(x) for rets in all_returns for x in rets), default=0.0)
    return [[x / top if top else 0.0 for x in rets] for rets in all_returns]


def weights(scores, criticals, lengths, groups, gamma, judge_reward, baseline, norm):
    """The whole chain for a set of meetings -> (rewards, returns, baselines, weights)."""
    rw = [rewards(n, c, s, judge_reward) for n, c, s in zip(lengths, criticals, scores)]
    rets = [discounted(r, gamma) for r in rw]
    base = baselines(rets, groups, baseline)
    return rw, rets, base, advantages(rets, norm, base)


def reference_trajectory_weights(scores, gamma):
    """The authors' two functions, re-typed line for line from preprocessing.py. Used by
    selftest.py only, to check discounted() and advantages(..., "trajectory")."""
    T = len(scores)
    new_scores = [0] * T
    cumulative_reward = 0
    for t in reversed(range(T)):
        cumulative_reward = gamma * cumulative_reward + scores[t]
        new_scores[t] = cumulative_reward
    max_abs = max(abs(s) for s in new_scores)
    return [s / max_abs if max_abs != 0 else 0.0 for s in new_scores]
