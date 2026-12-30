"""A scripted stand-in for the language model. FOR SMOKE TESTS ONLY.

It reads the prompt, works out which kind of turn is being asked for, and answers in the
right format - sometimes well, sometimes badly, sometimes malformed on purpose, so the
error-handling paths run too. It lets every script be exercised end to end on a laptop in
seconds. Its numbers mean nothing.

The advisor, chair and settlement branches are the same as in the shared mock, so a
scripted meeting replays identically in both (selftest.py relies on this).
"""
import json
import random
import re

import data
import meeting
import oracle

STRATEGIES = (
    "Ask each participant what they have not yet shared",
    "Press for the exact figures before deciding",
    "Ask the quietest participant what worries them",
    "Check which constraints are firm and which are rumours",
    "Summarise what is on the record and ask what is missing",
    "Credit only the facts that are on the record",
)


class MockChat:
    name = "mock"

    def __init__(self, seed=0, skill=0.7, perfect=False):
        """perfect=True: advisors reveal exactly the facts that matter, the chair records
        the answer key, nothing is malformed. Used by the selftest to prove that a
        meeting CAN be solved under the turn protocol."""
        self.rng = random.Random(seed)
        self.skill = 1.0 if perfect else skill
        self.noise = 0.0 if perfect else 1.0
        self._by_desc = None

    def chat(self, messages, max_tokens=128, temperature=0.8, top_p=0.95, top_k=20, n=1):
        return [self._one(messages[-1]["content"]) for _ in range(n)]

    # ---- helpers ----
    def _scenario(self, text):
        if self._by_desc is None:
            self._by_desc = {s["description"]: s for s in data.load_all()}
        m = re.search(r"(?:Meeting|Decision to be made): (.+)", text)
        return self._by_desc.get(m.group(1).strip()) if m else None

    @staticmethod
    def _record_ids(text):
        m = re.search(r"On the record so far.*?:\n(.*?)\n\nMeeting so far", text, re.S)
        block = m.group(1) if m else text
        return set(re.findall(r"^\s+(PF\d+) \(from", block, re.M)) | \
            set(re.findall(r"puts (PF\d+) on the record", text))

    # ---- one reply ----
    def _one(self, text):
        rng = self.rng
        if "Your task is to select top strategies" in text:     # the PRM (judge)
            n = text.count('"from": "gpt"')
            if rng.random() < 0.08 * self.noise:
                return "I think the first strategy mattered most."      # not JSON
            picked = sorted(rng.sample(range(1, n + 1), rng.randint(0, n))) if n else []
            if rng.random() < 0.04 * self.noise:
                picked.append(n + 7)                # an index that does not exist
            return json.dumps({"indexes": picked, "reasoning": "scripted"})
        if text.rstrip().endswith("strategy is:"):              # the strategist
            roll = rng.random()
            if roll < 0.03 * self.noise:
                return ""
            line = rng.choice(STRATEGIES)
            if roll < 0.10 * self.noise:
                return line                         # the "Strategy:" tag is missing
            if roll < 0.14 * self.noise:
                return "Let me think about the state of the meeting.\nStrategy: %s" % line
            return "Strategy: %s" % line
        s = self._scenario(text)
        if s is None:
            return "ok"
        on_record = self._record_ids(text)
        if "Record the final decision now" in text:             # the settlement
            if rng.random() < 0.05 * self.noise:
                return '{"decisions": {"unfinished": '
            gold, _, _ = oracle.solve(s)
            needed = meeting.required_reveals(s)
            cover = len(needed & on_record) / max(1, len(needed))
            keep = 1.0 if not self.noise else 0.3 + 0.7 * cover * self.skill
            out = {"decisions": {k: v if rng.random() < keep else ""
                                 for k, v in gold["decisions"].items()},
                   "commitments": [c for c in gold["commitments"] if rng.random() < keep],
                   "credited_facts": gold["credited_facts"],
                   "justification_fact_ids": [f for f in gold["justification_fact_ids"]
                                              if rng.random() < keep],
                   "revealed": sorted(on_record)}
            return json.dumps(out)
        if '"say"' in text:                                     # an advisor
            me = next((a for a in s["agents"]
                       if text.startswith("You are %s, %s." % (a["name"], a["role"]))), None)
            if me is None or rng.random() < 0.04 * self.noise:
                return "I would rather not say more just now."
            roles = meeting.fact_roles(s)
            reveal = []
            for fid, fact in s["private_facts"].items():
                if fact["owner"] != me["agent_id"] or fid in on_record:
                    continue
                p = 0.1 * self.noise if roles[fid] == "distractor" else self.skill
                if rng.random() < p:
                    reveal.append(fid)
            reveal.sort(key=lambda f: roles[f] != "decisive")
            if "at most one fact" in text and rng.random() >= 0.1 * self.noise:
                reveal = reveal[:1]                             # else: names too many
            if rng.random() < 0.03 * self.noise:
                reveal.append("PF999")                          # an id that does not exist
            return json.dumps({"say": "Here is what I can tell you from my side.",
                               "reveal": reveal})
        if "Reply with what you say" in text:                   # the chair speaking
            others = [a["name"] for a in s["agents"] if a["agent_id"] != s["decision_maker"]]
            return "%s, what do you know that bears on this?" % rng.choice(others)
        return "ok"
