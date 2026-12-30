"""Checks the data, the meeting, the prompts and the reward arithmetic of this folder.

    python selftest.py

No model and no GPU: a minute or two on a laptop. Every check prints PASS or FAIL.

The last check compares this folder with the shared `common/` package the other baselines
use (same prompts, same scores, same meetings turn for turn). It runs only when that
folder sits next to epo/; when epo/ has been copied somewhere on its own, it is skipped.
"""
import collections
import os
import random
import sys

import data
import episode
import meeting
import oracle
import prompts
import rewards
import runlog
import verifier
from mock_llm import MockChat

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print("%s  %s%s" % ("PASS" if ok else "FAIL", name, ("  - " + detail) if detail else ""),
          flush=True)


class FixedStrategist:
    label = "fixed"

    def propose(self, messages):
        return "Strategy: Ask what each participant has not yet shared"


def main():
    rows = data.load_all()
    ids = data.split_ids()
    by_uid = {s["uid"]: s for s in rows}

    # ------------------------------------------------------------ data and split
    check("1100 scenarios, 100 per domain",
          len(rows) == 1100 and set(collections.Counter(
              s["domain"] for s in rows).values()) == {100})
    sizes = {k: len(v) for k, v in ids.items()}
    check("split is train 720 / valid 45 / test_seen 135 / test_unseen 200", sizes == {
        "train": 720, "valid": 45, "test_seen": 135, "test_unseen": 200}, str(sizes))
    sha = runlog._file_sha(data.SPLIT_FILE)
    check("data/split.json is the split the other baselines use (sha256)",
          sha == data.SPLIT_SHA256, "found %s" % sha)
    train_domains = {by_uid[u]["domain"] for u in ids["train"] + ids["valid"]}
    check("the two unseen domains never appear in train or valid",
          not train_domains & set(data.UNSEEN_DOMAINS))

    # ------------------------------------------------------------ checks and verifier
    rejected, unsolved, weak = [], [], []
    for s in rows:
        for block in ("content_checks", "provenance_checks"):
            for cid, expr in s[block].items():
                try:
                    verifier.validate_check(expr)
                except (ValueError, SyntaxError) as e:
                    rejected.append("%s %s: %s" % (s["uid"], cid, e))
        gold, revealed, problems = oracle.solve(s)
        if problems or not verifier.score(s, gold, revealed)["success"]:
            unsolved.append(s["uid"])
        if verifier.score(s, None, revealed)["checks_passed"] != 0:
            weak.append(s["uid"])
    check("every check expression passes the safety whitelist", not rejected,
          "; ".join(rejected[:2]))
    check("every scenario has an answer that passes all of its checks; no settlement "
          "scores zero", not unsolved and not weak, str((unsolved + weak)[:5]))

    # ------------------------------------------------------------ the meeting with a strategist
    perfect, fixed = MockChat(perfect=True), FixedStrategist()
    per_meeting, per_meeting_speak = collections.Counter(), collections.Counter()
    over, not_solved, leaks, shape = [], [], [], []
    for s in rows:
        rec = episode.run_episode(s, perfect, None, fixed)
        steps, msgs = rec["epo"]["steps"], rec["epo"]["messages"]
        per_meeting[len(steps)] += 1
        per_meeting_speak[sum(st["kind"] == "speak" for st in steps)] += 1
        if rec["summary"]["turns_used"] > rec["summary"]["turn_cap"]:
            over.append(s["uid"])
        if not rec["summary"]["success"]:
            not_solved.append(s["uid"])

        # shape of the strategist's conversation, and of what the chair was told
        roles = [m["role"] for m in msgs]
        chair_turns = [t for t in rec["transcript"] if t["is_chair"]]
        if roles != ["system"] + ["user", "assistant"] * len(steps) \
                or len(chair_turns) != len(steps) \
                or any(t.get("strategy") != st["strategy"]
                       for t, st in zip(chair_turns, steps)) \
                or steps[-1]["kind"] != "settle" \
                or "the first strategy is:" not in msgs[1]["content"]:
            shape.append(s["uid"])

        # what the strategist and the judge are shown
        chair = s["decision_maker"]
        text = "\n".join(m["content"] for m in msgs) + "\n" + rec["epo"]["closing_turns"]
        text += "\n" + prompts.prm_messages(s, msgs, rec["epo"]["closing_turns"],
                                            7.0)[0]["content"]
        visible = {fact["text"] for fid, fact in s["private_facts"].items()
                   if fact["owner"] == chair or fid in rec["revealed"]}
        for fid, fact in s["private_facts"].items():
            if fact["owner"] != chair and fid not in rec["revealed"] \
                    and fact["text"] in text:
                leaks.append("%s: unrevealed %s" % (s["uid"], fid))
            if fact["trigger"] in text or fact["motive"] in text:
                leaks.append("%s: trigger/motive of %s" % (s["uid"], fid))
        secret = list(s["content_checks"].values()) + list(s["provenance_checks"].values()) \
            + list(s["acceptance_conditions"]) + [d["why"] for d in s["decisive_facts"]] \
            + [x["c_f_reason"] for x in s["private_facts"].values()]
        if any(x and x in text and not any(x in seen for seen in visible) for x in secret):
            leaks.append("%s: part of the answer key" % s["uid"])
    check("a strategy is written at every chair turn: 2 per meeting in 480 scenarios, "
          "3 in 620", dict(per_meeting) == {2: 480, 3: 620}, str(dict(per_meeting)))
    check("the strategist's conversation alternates human/gpt, ends on the settlement "
          "turn, and each strategy reaches the chair's turn it was written for",
          not shape, str(shape[:3]))
    check("the strategist and the judge never see an unrevealed fact of another "
          "participant, a trigger, a motive or the answer key", not leaks,
          "; ".join(leaks[:3]))
    check("no meeting runs past its turn_cap", not over, str(over[:3]))
    check("a perfectly played meeting with a strategist is Solved in all 1100 scenarios",
          not not_solved, "%d not solved" % len(not_solved))

    hint = prompts.strategy_hint(rows[0], "Ask Dana about the audit")
    with_hint = prompts.chair_turn(rows[0], {}, [], hint)[1]["content"]
    settle_hint = prompts.chair_settle(rows[0], {}, [], hint)[1]["content"]
    check("the strategy reaches the chair as the authors' sentence, when speaking and "
          "when settling; an empty strategy adds nothing",
          hint in with_hint and hint in settle_hint
          and prompts.strategy_hint(rows[0], "") is None
          and "proposed by an expert is: Ask Dana about the audit, which may help" in hint)

    # ------------------------------------------------------------ strategy parsing
    cases = [("Strategy: Ask Dana about the audit", ("Ask Dana about the audit", True)),
             ("strategy:   press for dates  ", ("press for dates", True)),
             ("Let me think.\nStrategy: Ask who signed off", ("Ask who signed off", True)),
             ("**Strategy:** Confirm the budget", ("Confirm the budget", True)),
             ("Ask about the budget first", ("Ask about the budget first", False)),
             ("<think>hmm</think>Strategy: Summarise", ("Summarise", True)),
             ("Strategy: None", ("", True)), ("", ("", False))]
    bad = [raw for raw, want in cases if episode.parse_strategy(raw)[:2] != want]
    long_one = episode.parse_strategy("Strategy: " + "word " * 60)
    check("strategy parsing (tag, missing tag, reasoning before it, empty, too long)",
          not bad and long_one[2] and len(long_one[0].split()) == episode.MAX_STRATEGY_WORDS,
          str(bad))

    # ------------------------------------------------------------ rewards
    rng = random.Random(0)
    worst = 0.0
    for _ in range(2000):
        r = [rng.choice([0.0, 1.0, rng.random()]) for _ in range(rng.randint(1, 6))]
        mine = rewards.advantages([rewards.discounted(r, 0.99)], "trajectory")[0]
        ref = rewards.reference_trajectory_weights(r, 0.99)
        worst = max(worst, max(abs(a - b) for a, b in zip(mine, ref)))
    rule = (rewards.rewards(3, [1], 0.4) == [1.0, 0.0, 0.4]
            and rewards.rewards(3, [3], 0.4) == [0.0, 0.0, 1.0]
            and rewards.rewards(2, [], 0.0) == [0.0, 0.0]
            and rewards.rewards(2, [1, 2], 0.3) == [1.0, 1.0])
    two = rewards.advantages([[0.99 * 0.2, 0.2], [0.99 * 0.9, 0.9]], "trajectory")
    ds = rewards.advantages([[0.99 * 0.2, 0.2], [0.99 * 0.9, 0.9]], "dataset")
    check("returns and per-meeting weights equal the authors' preprocessing.py on 2000 "
          "random cases; the reward rule (named -> 1, last -> score)",
          worst < 1e-12 and rule, "largest difference %.2e" % worst)
    check("'trajectory' gives a 20% meeting and a 90% meeting the same weights; "
          "'dataset' keeps them apart",
          two[0] == two[1] and abs(ds[0][1] - 0.2 / 0.9) < 1e-12 and ds[1][1] == 1.0,
          "trajectory %s, dataset %s" % (two, [[round(x, 3) for x in w] for w in ds]))
    scored = (rewards.rewards(3, [1], 0.0, "score") == [0.0, 0.0, 0.0]
              and rewards.rewards(3, [1, 3], 0.4, "score") == [0.4, 0.0, 0.4]
              and rewards.rewards(3, [2], 0.4, "score") == [0.0, 0.4, 0.4]
              and rewards.rewards(2, [], 0.7, "score") == [0.0, 0.7])
    check("'--judge_reward score': a named strategy earns the meeting's score, so a "
          "failed meeting rewards nothing whatever the judge names", scored)

    # three scenarios: A has a good and a bad rollout, B two equal ones, C a single one
    scores = [0.9, 0.1, 0.5, 0.5, 0.8]
    groups = ["A", "A", "B", "B", "C"]
    crit = [[1], [1], [1, 2], [1, 2], [1]]
    _, rets, base, w = rewards.weights(scores, crit, [2] * 5, groups, 0.99,
                                       "score", "scenario", "dataset")
    centred = all(abs(w[i][p] + w[j][p]) < 1e-12 for i, j in ((0, 1), (2, 3))
                  for p in range(2))
    top = max(abs(x) for ws in w for x in ws)
    check("'--advantage_baseline scenario': the worse rollout of a scenario gets negative "
          "weights, each scenario is centred on 0, a lone rollout gets 0",
          centred and all(x > 0 for x in w[0]) and all(x < 0 for x in w[1])
          and w[2] == [0.0, 0.0] and w[4] == [0.0, 0.0] and abs(top - 1.0) < 1e-12,
          "weights %s" % [[round(x, 3) for x in ws] for ws in w])
    _, rets_d, base_d, w_d = rewards.weights(scores, crit, [2] * 5, groups, 0.99,
                                             "score", "dataset", "dataset")
    mean_d = [sum(ws[p] for ws in w_d) / 5 for p in range(2)]
    check("'--advantage_baseline dataset': weights average to 0 at every strategy "
          "position, some negative",
          all(abs(m) < 1e-12 for m in mean_d) and min(x for ws in w_d for x in ws) < 0,
          "means %s" % mean_d)
    worst = 0.0
    for _ in range(500):
        n = rng.randint(1, 4)
        s = rng.random()
        c = sorted(rng.sample(range(1, n + 1), rng.randint(0, n)))
        r, _, b, mine = rewards.weights([s], [c], [n], ["x"], 0.99, **rewards.AUTHORS)
        ref = rewards.reference_trajectory_weights(r[0], 0.99)
        worst = max(worst, max(abs(a - x) for a, x in zip(mine[0], ref)))
    check("the authors' rule (--judge_reward one --advantage_baseline none "
          "--advantage_norm trajectory) still equals their code on 500 random meetings",
          worst < 1e-12 and not any(b[0]), "largest difference %.2e" % worst)

    parses = [('{"indexes": [1, 3], "reasoning": "x"}', 3, ([1, 3], True, 0)),
              ('```json\n{"indexes": [2, 2, 9]}\n```', 3, ([2], True, 2)),
              ('{"indexes": [1], "reasoning": "cut off mid sente', 2, ([1], True, 0)),
              ('{"indexes": 2, "reasoning": ""}', 3, ([2], True, 0)),
              ('{"indexes": [], "reasoning": "none"}', 3, ([], True, 0)),
              ("the first one mattered", 3, ([], False, 0))]
    bad = [p[0] for p in parses if rewards.parse_indexes(p[0], p[1]) != p[2]]
    check("reading the judge's reply (JSON, fenced, cut off, out-of-range, not JSON)",
          not bad, str(bad))

    # ------------------------------------------------------------ parity with common/
    parent = os.path.dirname(data.ROOT)
    if not os.path.isdir(os.path.join(parent, "common")):
        print("SKIP  comparison with the shared common/ package (not present next to epo/)")
    else:
        sys.path.insert(0, parent)
        import common.data as c_data
        import common.meeting as c_meeting
        import common.mock_llm as c_mock
        import common.prompts as c_prompts
        import common.verifier as c_verifier
        diff = []
        same_split = c_data.split_ids() == ids and \
            [s["uid"] for s in c_data.load_all()] == [s["uid"] for s in rows]
        if not same_split:
            diff.append("the split or the scenario order")
        for s in rows:
            gold, revealed, _ = oracle.solve(s)
            half = dict(gold, credited_facts=list(s["private_facts"])[:3])
            for settlement, rev in ((gold, revealed), (half, set()), (None, revealed)):
                if verifier.score(s, settlement, rev) != c_verifier.score(s, settlement, rev):
                    diff.append("%s: score" % s["uid"])
            a = meeting.Meeting(s, MockChat(seed=3))
            b = c_meeting.Meeting(s, c_mock.MockChat(seed=3))
            for m in (a, b):
                while True:
                    state = m.advance()
                    if state == "done":
                        break
                    if state == "closing":
                        m.chair_settle()
                        break
                    m.chair_speak("Ask for what you need.")
            if a.record() != b.record():
                diff.append("%s: a scripted meeting plays out differently" % s["uid"])
            mid = a.transcript[:len(a.transcript) // 2]
            rev = {f: t for f, t in a.revealed.items() if t <= len(mid)}
            for ag in s["agents"]:
                aid = ag["agent_id"]
                for tr, rv in (([], {}), (mid, rev)):
                    if aid == s["decision_maker"]:
                        same = prompts.chair_turn(s, rv, tr) == c_prompts.chair_turn(s, rv, tr) \
                            and prompts.chair_turn(s, rv, tr, "x") == \
                            c_prompts.chair_turn(s, rv, tr, "x") \
                            and prompts.chair_settle(s, rv, tr) == \
                            c_prompts.chair_settle(s, rv, tr)
                    else:
                        same = prompts.advisor_turn(s, aid, rv, tr) == \
                            c_prompts.advisor_turn(s, aid, rv, tr)
                    if not same:
                        diff.append("%s: prompt of %s" % (s["uid"], aid))
        check("same as the shared common/ package on all 1100 scenarios: split, scores, "
              "every participant's prompt, and a scripted meeting turn for turn",
              not diff, "; ".join(diff[:3]))

    print("\nstrategies per meeting: %s   (when the chair speaks: %s)"
          % (dict(sorted(per_meeting.items())), dict(sorted(per_meeting_speak.items()))))
    print("%d of %d checks passed" % (sum(RESULTS), len(RESULTS)))
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
