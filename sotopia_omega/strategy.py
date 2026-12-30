"""Dynamic strategy injection: which strategy the expert is given at each of its actions.

    NSC  Native Strategy Clone          the shared prompt, nothing added
    SSI  Simple Strategy Injection      one extra sentence (omega_prompts.SSI)
    NSI  Negotiation Strategy Injection hidden slow-thinking call(s), whose draft the
                                        expert is then asked to say in its own voice

WHICH ACTIONS CAN BE INJECTED (`eligible`)

    --who all (chosen, O1)        every participant's actions; --who chair: the chair's only
    --rate_from round1 (chosen, O4)
                                  only after every participant has had one turn - the
                                  paper's warm-up (its first six turns are plain; a first
                                  round here is 5 to 7 turns). --rate_from opening: from
                                  the first action
    settlement (chosen, O6)       never injected; --inject_settlement injects it too

    With the chosen settings an eligible action exists only when the meeting goes on after
    the first round: turn_cap >= participants + 3, which holds for 418 of the 720 train
    scenarios. In the other 302 a "dsi" meeting is played exactly like a "raw" one.

WHAT IS DECIDED AT AN ELIGIBLE ACTION (`mode`, i.e. --corpus)

    dsi   the paper's dynamic rule: rate the meeting (rating.py), apply the threshold
          function. Once NSI has been chosen the rest of the meeting is NSI for everyone,
          with no further rating - as in the released generator, where `into_hard` is a
          property of the dialogue, not of an agent.
    nsi   always NSI (the paper's "NSI" variant)
    ssi   always SSI
    raw   nothing is ever injected: no Injector is built at all (the paper's "Raw")

Every choice, rating and hidden draft is stored on the turn it was made for (`omega`), so
conversations.json shows why each action was written the way it was.
"""
import collections
import re

import meeting
import omega_prompts
import rating

MODES = ("dsi", "raw", "nsi", "ssi")
NAMES = {"dsi": "dynamic strategy injection", "raw": "Raw (no injection)",
         "nsi": "always NSI", "ssi": "always SSI"}


def _side_temperature(args):
    t = getattr(args, "side_temperature", -1)
    return None if t is None or t < 0 else t


class Injector:
    def __init__(self, mode, args, side_llm):
        if mode not in ("dsi", "nsi", "ssi"):
            raise ValueError("no injector for mode %r" % mode)
        self.mode, self.args, self.llm = mode, args, side_llm
        self.into_nsi = False               # the meeting has switched to NSI for good
        self.points = 0                     # eligible actions so far
        self.used = collections.Counter()   # strategy -> eligible actions that got it

    # ---- where ----
    def eligible(self, m, agent_id, kind):
        if self.args.who == "chair" and agent_id != m.chair:
            return False
        if kind == "settle" and not self.args.inject_settlement:
            return False
        if self.args.rate_from == "round1" and m.t < len(m.order):
            return False
        return True

    # ---- what ----
    def before(self, m, agent_id, kind):
        """-> (instruction or None, {"omega": what was decided and why})"""
        info = {"strategy": "nsc", "eligible": False}
        if not self.eligible(m, agent_id, kind):
            return None, {"omega": info}
        info["eligible"] = True
        info["needed_facts_on_record"] = round(rating.progress(m), 4)
        self.points += 1
        if self.mode != "dsi":
            choice = self.mode
        elif self.into_nsi:
            choice, info["carried_over"] = "nsi", True
        else:
            a = self.args
            info["rating"] = rating.exact(m) if a.signal == "exact" else rating.rate(
                m, self.llm, a.rating_samples, a.rating_max_tokens, _side_temperature(a))
            choice = rating.choose(info["rating"]["goal_c"], info["rating"]["goal_p"],
                                   a.goal_c, a.goal_c_high, a.goal_p)
        is_chair = agent_id == m.chair
        instruction = None
        if choice == "nsi":
            if self.mode == "dsi":
                self.into_nsi = True
            draft, info["thinking"] = self._slow(m, agent_id)
            if draft:
                instruction = omega_prompts.nsi_instruction(draft, is_chair)
            else:                           # nothing usable came back: the turn is plain
                m._problem("slow workflow gave no draft; the turn was played plain")
                info["nsi_failed"], choice = True, "nsc"
        elif choice == "ssi":
            instruction = omega_prompts.ssi(is_chair)
        info["strategy"] = choice
        self.used[choice] += 1
        return instruction, {"omega": info}

    # ---- the slow workflow ----
    def _slow(self, m, agent_id):
        """The hidden thinking before an NSI action. -> (the draft or "", what was
        thought: one entry per call, with the raw reply)."""
        a = self.args
        groups = [(1, 2, 3)] if a.nsi_calls == 1 else [(1,), (2,), (3,)]
        thought, calls = {}, []
        for steps in groups:
            raw = m.side_call(self.llm, omega_prompts.nsi(
                m.s, agent_id, m.revealed, m.transcript, steps,
                {k: v for k, v in thought.items() if k not in steps},
                m.cfg.max_reveals_per_turn),
                a.nsi_max_tokens if len(steps) > 1 else max(96, a.nsi_max_tokens // 3),
                _side_temperature(a))[0]
            got = read_steps(raw, steps)
            calls.append({"steps": list(steps), "raw": raw,
                          "read": {"step%d" % k: v for k, v in got.items()}})
            if len(got) < len(steps):
                m._problem("slow workflow: a hidden reply was missing step(s) %s"
                           % ", ".join(str(k) for k in steps if k not in got))
            thought.update(got)
        return thought.get(3, ""), calls

    def summary(self):
        return {"eligible_actions": self.points, "strategies": dict(self.used),
                "switched_to_nsi": self.into_nsi}


def eligible_actions(scenario, args):
    """How many actions of a meeting on this scenario can be injected under `args`,
    worked out from the turn order alone (no model). -> (eligible, all actions)"""
    m = meeting.Meeting(scenario, None)
    probe = Injector("dsi", args, None)
    eligible, slot = 0, 1
    while True:
        speaker = m._speaker(slot)
        closing = slot > m.talk_slots or (speaker == m.chair
                                          and not m._advisor_can_still_speak(slot))
        m.t = slot - 1
        eligible += probe.eligible(m, m.chair if closing else speaker,
                                   "settle" if closing else "speak")
        if closing:
            return eligible, slot
        slot += 1


def read_steps(raw, steps):
    """{step number: text} from a hidden reply. Reads the JSON when it is whole, and the
    individual "stepK": "..." pairs when the reply was cut off."""
    out = {}
    obj = meeting.extract_json(raw)
    if isinstance(obj, dict):
        inner = obj.get("thought") if isinstance(obj.get("thought"), dict) else obj
        for k in steps:
            value = inner.get("step%d" % k)
            if isinstance(value, (list, dict)):
                value = str(value)
            if isinstance(value, str) and value.strip():
                out[k] = meeting.clean_text(value, 600)
    for k in steps:
        if k in out:
            continue
        found = re.search(r'"step%d"\s*:\s*"((?:[^"\\]|\\.)*)' % k, raw or "")
        if found and found.group(1).strip():
            out[k] = meeting.clean_text(
                found.group(1).replace('\\"', '"').replace("\\n", " "), 600)
    return out
