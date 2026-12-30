"""A scripted stand-in for the language model. FOR SMOKE TESTS ONLY.

It reads the prompt, works out which kind of turn is being asked for, and answers in the
right format - sometimes well, sometimes badly, sometimes malformed on purpose, so the
error-handling paths run too. It lets every script be exercised end to end on a laptop in
seconds. Its numbers mean nothing.
"""
import json
import random
import re

from common import data, meeting, oracle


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
        rng, s = self.rng, self._scenario(text)
        if "following sentences" in text:                       # a verdict (critic)
            options = re.findall(r"^(?:No|Yes),[^\n]*\.$", text, re.M)
            if not options or rng.random() < 0.05 * self.noise:
                return "I am not sure."
            needed = meeting.required_reveals(s) if s else set()
            cover = len(needed & self._record_ids(text)) / max(1, len(needed))
            pick = 0 if cover < 0.34 else 1 if cover < 1 else 2
            if rng.random() < 0.15 * self.noise:
                pick = rng.randrange(len(options))
            return options[min(pick, len(options) - 1)]
        if "Reply with one word" in text:                       # a label (annotator)
            m = re.search(r"Reply with one word: (.+?)\.", text)
            words = re.findall(r"[a-z_]+", m.group(1).replace(" or ", " ")) if m else []
            return rng.choice(words) if words else "ask"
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
