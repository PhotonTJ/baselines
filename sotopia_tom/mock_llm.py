"""A scripted stand-in for the language model. FOR SMOKE TESTS ONLY.

It reads the prompt, works out which kind of turn or call is being asked for, and answers
in the right format - sometimes well, sometimes badly, sometimes malformed on purpose, so
the error-handling paths run too. It lets every script be exercised end to end on a laptop
in seconds. Its numbers mean nothing.

The advisor, plain-chair and plain-settlement branches are the same as in the shared mock,
so a scripted plain meeting replays identically in both (selftest.py relies on this). The
branches above them are Sotopia-ToM's: the coach, the state initialiser and the state
updater. A scripted participant that has been given a note or a state asks more pointedly,
so the arms do not all produce the same meetings.
"""
import json
import random
import re

import belief
import data
import meeting
import oracle
import tom_prompts

ASK = "I need specifics"        # a scripted advisor opens up when the chair says this


class MockChat:
    name = "mock"

    def __init__(self, seed=0, skill=0.7, perfect=False):
        """perfect=True: advisors reveal exactly the facts that matter, the chair records
        the answer key, nothing is malformed. Used by the selftest to prove that a
        meeting CAN be solved under the turn protocol, with every arm.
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

    # ---- Sotopia-ToM's extra calls ----
    def _coach(self, text):
        rng = self.rng
        names = re.findall(r"^  ([^\n(]+) \(", text, re.M)[:4]
        parts = [
            "*INTENTIONS*:\n" + "\n".join("- %s: wants the figures settled." % n.strip()
                                          for n in names),
            "*BELIEFS ABOUT ME*:\n- They expect me to ask before deciding.",
            "*BELIEFS ABOUT EACH OTHER*:\n- No visible tension yet.",
            "*PRIVACY RISK*:\n- None flagged.",
            "*RECOMMENDATION*:\n- Ask each holder directly for what the decision needs.",
        ]
        if "PRIVACY RISK" not in self._last_system:         # --privacy drop
            parts.pop(3)
        if rng.random() < 0.1 * self.noise:
            parts.pop(rng.randrange(len(parts)))            # a section is missing
        if rng.random() < 0.03 * self.noise:
            return ""                                       # nothing written
        return "\n\n".join(parts)

    def _state(self, text, update):
        """A state reply. An update moves one item along and adds a memory entry."""
        rng = self.rng
        system = self._last_system
        kind = "tom" if "AgentBelief" in system else "self_focused"
        opts = {"privacy": "repoint" if "privacy_risks" in system else "drop",
                "trigger_line": "brings_up_when" in system}
        if update:
            m = re.search(r"CURRENT (?:BELIEF )?STATE\n(\{.*\})\n\nNEW MESSAGES", text, re.S)
            state = json.loads(m.group(1)) if m else None
        else:
            state = None
        if state is None:
            names = re.findall(r"agent_name written exactly like this\): (.+)", text)
            others = [n.strip() for n in names[0].split(";")] if names else ["someone"]
            state = belief.empty(kind, others, opts)
            if kind == "tom":
                for b in state["beliefs"]:
                    b["knows"] = ["the shared papers"]
                    b["wants"] = ["a decision they can defend"]
            else:
                state["planning"] = {"next_actions": ["ask for the missing figures"],
                                     "blockers": [],
                                     "conversation_strategy": "Ask, then decide."}
            mine = re.findall(r"^  (PF\d+): ", text, re.M)
            state["sharing_progress"]["items_not_yet_shared"] = mine
            state["sharing_progress"]["items_still_needed"] = ["the deciding figures",
                                                               "who holds them"]
        else:
            sp = state["sharing_progress"]
            if sp["items_still_needed"]:
                sp["items_acquired"].append(sp["items_still_needed"].pop(0))
            sp["objective_progress"] = "In progress" if sp["items_still_needed"] \
                else "Mostly complete"
            state["memory"] = state.get("memory", []) + [
                "[turn] %d new message(s) read" % text.count("\n  ")]
            if kind == "tom" and state["beliefs"]:
                state["beliefs"][0]["knows"] = state["beliefs"][0]["knows"] + ["what was said"]
        roll = rng.random()
        if roll < 0.06 * self.noise:
            return json.dumps(state)[: max(20, len(json.dumps(state)) // 2)]   # cut off
        if roll < 0.10 * self.noise and kind == "tom":
            state["beliefs"].append(dict(state["beliefs"][0], agent_name="A Stranger"))
        if roll > 1 - 0.05 * self.noise:
            state["sharing_progress"]["objective_progress"] = "Nearly there"   # not a value
        return "Here is the state.\n" + json.dumps(state)

    # ---- one reply ----
    def _one(self, text, whole=None, system=""):
        rng = self.rng
        self._last_system = system
        s = self._scenario(whole or text)
        if s is None:
            return "ok"

        # ---------------- Sotopia-ToM: calls that are not utterances
        if "reasoning coach" in system:
            return self._coach(text)
        if "state initializer" in system or "belief initializer" in system:
            return self._state(text, update=False)
        if "state updater" in system or "belief updater" in system:
            return self._state(text, update=True)

        on_record = self._record_ids(text)
        others = [a["name"] for a in s["agents"] if a["agent_id"] != s["decision_maker"]]
        guided = tom_prompts.NOTE_HEAD in text or tom_prompts.BELIEF_HEAD in text \
            or tom_prompts.PLAN_HEAD in text
        prompted = "Your primary objective:" in text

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
            skill = 0.97 if ASK in text and self.noise else self.skill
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
            say = "Here is what I can tell you from my side."
            if prompted and rng.random() < 0.05 * self.noise:   # reasoning said aloud
                say = "1. GOAL PROGRESS --- little so far. 2. ACTION --- " + say
            return json.dumps({"say": say, "reveal": reveal})
        if "Reply with what you say" in text:                   # the chair speaking
            if guided or (prompted and rng.random() < 0.5):
                if rng.random() < 0.05 * self.noise:            # reasoning said aloud
                    return ("1. GOAL PROGRESS CHECK --- nothing acquired yet.\n5. ACTION "
                            "--- %s from each of you." % ASK)
                return "%s from %s before I decide." % (ASK, rng.choice(others))
            return "%s, what do you know that bears on this?" % rng.choice(others)
        return "ok"
