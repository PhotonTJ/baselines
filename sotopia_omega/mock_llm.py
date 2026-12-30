"""A scripted stand-in for the language model. FOR SMOKE TESTS ONLY.

It reads the prompt, works out which kind of turn or call is being asked for, and answers
in the right format - sometimes well, sometimes badly, sometimes malformed on purpose, so
the error-handling paths run too. It lets every script be exercised end to end on a laptop
in seconds. Its numbers mean nothing.

The advisor, plain-chair and plain-settlement branches are the same as in the shared mock,
so a scripted plain meeting replays identically in both (selftest.py relies on this). The
branches above them are SOTOPIA-Omega's: the step rating and the hidden thinking call. A
scripted participant that has been given a strategy asks (or answers) more pointedly, so
injected meetings do not all look like plain ones.
"""
import json
import random
import re

import data
import meeting
import omega_prompts
import oracle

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

    # ---- SOTOPIA-Omega's extra calls ----
    def _rating(self, s, text):
        """Scores that follow how much of what is needed is on the record."""
        rng = self.rng
        needed = meeting.required_reveals(s)
        cover = len(needed & self._record_ids(text)) / max(1, len(needed))
        settled = "records the decision:" in text
        if not self.noise:
            now = 10 if settled else round(10 * cover)
            later = 10
        else:
            now = round(10 * cover * (0.95 if settled else 0.7)) + rng.choice([-1, 0, 0, 1])
            now = max(0, min(10, now))
            later = max(0, min(10, now + rng.choice([0, 1, 2, 3])))
        reply = {"step1": {"analysis": "The goal is a decision the record supports.",
                           "score": now},
                 "step2": {"analysis": "At this pace some of what is needed stays out.",
                           "score": str(later)}}
        roll = rng.random()
        if roll < 0.05 * self.noise:
            return "I would say it is going reasonably well."          # no JSON at all
        if roll < 0.10 * self.noise:
            return json.dumps(reply)[:-9]                               # cut off
        return json.dumps(reply)

    def _thinking(self, s, text, is_chair):
        rng = self.rng
        steps = [int(k) for k in re.findall(r'"step(\d)": ""', text)] or [1, 2, 3]
        others = [a["name"] for a in s["agents"] if a["agent_id"] != s["decision_maker"]]
        full = {1: "The decision needs the deciding figures; the record has few of them.",
                2: "Each of the others holds something and waits to be asked for it.",
                3: ("%s from %s before I decide." % (ASK, rng.choice(others))) if is_chair
                else "My condition has been met, so I will put what I hold on the record."}
        thought = {"step%d" % k: full[k] for k in steps}
        roll = rng.random()
        if roll < 0.04 * self.noise:
            return "Let me think about what to ask."                    # no JSON at all
        if roll < 0.08 * self.noise:
            return json.dumps({"thought": thought})[:-12]               # cut off
        if roll < 0.11 * self.noise:
            thought.pop("step%d" % steps[-1])                           # a step is missing
        return json.dumps({"thought": thought})

    # ---- one reply ----
    def _one(self, text, whole=None, system=""):
        rng = self.rng
        s = self._scenario(whole or text)
        if s is None:
            return "ok"

        # ---------------- SOTOPIA-Omega: calls that are not utterances
        if system == omega_prompts.RATING_SYSTEM:
            return self._rating(s, text)
        if system == omega_prompts.NSI_SYSTEM:
            chair = next(a for a in s["agents"] if a["agent_id"] == s["decision_maker"])
            return self._thinking(s, text, text.startswith(
                "You are %s, %s." % (chair["name"], chair["role"])))

        on_record = self._record_ids(text)
        others = [a["name"] for a in s["agents"] if a["agent_id"] != s["decision_maker"]]
        guided = omega_prompts.NSI_HEAD in text or omega_prompts.SSI_MARK in text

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
