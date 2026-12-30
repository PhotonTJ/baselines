"""A scripted stand-in for the language model. FOR SMOKE TESTS ONLY.

It reads the prompt, works out which kind of turn or call is being asked for, and answers
in the right format - sometimes well, sometimes badly, sometimes malformed on purpose, so
the error-handling paths run too. It lets every script be exercised end to end on a laptop
in seconds. Its numbers mean nothing.

The advisor, plain-chair and plain-settlement branches are the same as in the shared mock,
so a scripted plain meeting replays identically in both (selftest.py relies on this). The
branches above them are Sotopia-RL's: the relationship judge and the (switch) attribution
call.
"""
import json
import random
import re

import data
import meeting
import oracle
import rl_prompts

ASK = "I need specifics"        # a scripted advisor opens up when the chair says this


class MockChat:
    name = "mock"

    def __init__(self, seed=0, skill=0.7, perfect=False):
        """perfect=True: advisors reveal exactly the facts that matter, the chair records
        the answer key, nothing is malformed. Used by the selftest to prove that a
        meeting CAN be solved under the turn protocol, in every mode.
        seed=None (what --llm mock gives): the draws follow the run's --seed."""
        # seed=None: draw from the global generator, which the steps seed per meeting
        self.rng = random if seed is None else random.Random(seed)
        self.skill = 1.0 if perfect else skill
        self.noise = 0.0 if perfect else 1.0
        self._by_desc = None

    def chat(self, messages, max_tokens=128, temperature=0.8, top_p=0.95, top_k=20, n=1):
        whole = "\n".join(m["content"] for m in messages)
        return [self._one(messages[-1]["content"], whole, messages[0]["content"])
                for _ in range(n)]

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

    def _settlement(self, s, on_record):
        """A settlement of scripted quality: better the more of the needed facts are on
        the record. Same draws, in the same order, as the shared mock."""
        rng = self.rng
        gold, _, _ = oracle.solve(s)
        needed = meeting.required_reveals(s)
        cover = len(needed & on_record) / max(1, len(needed))
        keep = 1.0 if not self.noise else 0.3 + 0.7 * cover * self.skill
        return {"decisions": {k: v if rng.random() < keep else ""
                              for k, v in gold["decisions"].items()},
                "commitments": [c for c in gold["commitments"] if rng.random() < keep],
                "credited_facts": gold["credited_facts"],
                "justification_fact_ids": [f for f in gold["justification_fact_ids"]
                                           if rng.random() < keep],
                "revealed": sorted(on_record)}

    # ---- Sotopia-RL's extra calls ----
    def _judge(self, s, text):
        """A relationship score per participant; now and then malformed."""
        rng = self.rng
        reply = {a["agent_id"]: {"reasoning": "Took part civilly.",
                                 "score": rng.choice([-1, 0, 1, 1, 2, 3])}
                 for a in s["agents"]}
        roll = rng.random()
        if roll < 0.05 * self.noise:
            return "Everyone behaved reasonably."                       # no JSON at all
        if roll < 0.10 * self.noise:
            reply.pop(s["agents"][-1]["agent_id"])                      # one is missing
        return json.dumps(reply)

    def _attribution(self, text):
        """0-3 per utterance: more for a turn that put something on the record."""
        rng = self.rng
        keys = re.findall(r'"(Turn (\d+) by [^"]+)": 0', text.split("exactly these keys:")[-1])
        busy = {int(t) for t in re.findall(r"Turn (\d+) - [^\n]*\n    \(puts", text)}
        reply = {k: (3 if int(t) in busy else rng.choice([0, 1, 2])) for k, t in keys}
        if rng.random() < 0.05 * self.noise:
            return json.dumps(reply)[:-4]                               # cut off
        return json.dumps(reply)

    # ---- one reply ----
    def _one(self, text, whole=None, system=""):
        rng = self.rng
        s = self._scenario(whole or text)
        if s is None:
            return "ok"

        # ---------------- Sotopia-RL: calls that are not utterances
        if system == rl_prompts.JUDGE_SYSTEM:
            return self._judge(s, text)
        if system == rl_prompts.ATTR_SYSTEM:
            return self._attribution(text)

        on_record = self._record_ids(text)
        others = [a["name"] for a in s["agents"] if a["agent_id"] != s["decision_maker"]]
        guided = False

        # ---------------- the shared protocol (same as the shared mock)
        if "Record the final decision now" in text:             # the settlement
            if rng.random() < 0.05 * self.noise:
                return '{"decisions": {"unfinished": '
            return json.dumps(self._settlement(s, on_record))
        if '"say"' in text:                                     # an advisor
            me = next((a for a in s["agents"]
                       if text.startswith("You are %s, %s." % (a["name"], a["role"]))), None)
            if me is None or rng.random() < 0.04 * self.noise:
                return "I would rather not say more just now."
            roles = meeting.fact_roles(s)
            skill = self.skill
            if self.noise and (ASK in text or guided):
                skill = 0.97 if ASK in text else 0.88
            reveal = []
            for fid, fact in s["private_facts"].items():
                if fact["owner"] != me["agent_id"] or fid in on_record:
                    continue
                p = 0.1 * self.noise if roles[fid] == "distractor" else skill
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
            if guided:
                return "%s from %s before I decide." % (ASK, rng.choice(others))
            return "%s, what do you know that bears on this?" % rng.choice(others)
        return "ok"
