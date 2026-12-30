"""The prompting strategies ("arms") and what each one adds to a participant's turn.

    none          nothing: the shared prompts, word for word. The control row.
    basic         the paper's Basic prompt (Figure 10).
    cot           CoT-Privacy (Figure 11): silent step-by-step reasoning.
    tom_coach     ToM-Coach: before the turn, one STATELESS call reads everything the
                  participant can see and writes a 100-150 word note (Figure 13); the
                  participant is given the note and the ToM prompt (Figure 12).
    tom_belief    ToM-Belief: a JSON belief state is initialised before the meeting
                  (Figure 14) and updated before each of the participant's turns from the
                  messages since its last update (Figure 15); the participant is given the
                  state and the ToM prompt (Figure 12).
    self_focused  the paper's ablation of ToM-Belief (Figures 23-24): the same state with a
                  planning block in place of the beliefs about others.

One Scaffold object lives for one meeting. meeting.py asks it, before every turn, what to
add to that participant's prompt (`before`); the answer is an instruction for the prompt's
instruction slot and a `tom` block that is stored on the turn in conversations.json.

Nothing a coach or a state call returns is heard by the meeting: it reaches only the
prompt of the participant it was made for.
"""
import copy

import belief
import meeting
import tom_prompts

ARMS = ("none", "basic", "cot", "tom_coach", "tom_belief", "self_focused")
PAPER_ARMS = ("basic", "cot", "tom_coach", "tom_belief")
NAMES = {
    "none": "Plain participants (shared prompts)",
    "basic": "Sotopia-ToM: Basic",
    "cot": "Sotopia-ToM: CoT-Privacy",
    "tom_coach": "Sotopia-ToM: ToM-Coach",
    "tom_belief": "Sotopia-ToM: ToM-Belief",
    "self_focused": "Sotopia-ToM: Self-Focused (ablation)",
}
STATEFUL = {"tom_belief": "tom", "self_focused": "self_focused"}
# extra model calls per scaffolded turn (the state arms add one more per participant,
# before the meeting)
EXTRA_CALLS = {"none": 0, "basic": 0, "cot": 0, "tom_coach": 1, "tom_belief": 1,
               "self_focused": 1}
COACH_SECTIONS = ("INTENTIONS", "BELIEFS ABOUT ME", "BELIEFS ABOUT EACH OTHER",
                  "PRIVACY RISK", "RECOMMENDATION")


def options(args):
    return {"privacy": args.privacy, "trigger_line": not args.no_trigger_line}


def _temperature(value):
    """-1 = sample like the meeting (None for side_call); otherwise the value itself."""
    return None if value is None or value < 0 else value


def coach_sections(note, opts):
    wanted = [s for s in COACH_SECTIONS
              if not (s == "PRIVACY RISK" and opts["privacy"] == "drop")]
    upper = (note or "").upper()
    return {s: s in upper for s in wanted}


class Scaffold:
    def __init__(self, arm, args, aux_llm):
        if arm not in ARMS:
            raise SystemExit("unknown arm %r (one of %s)" % (arm, ", ".join(ARMS)))
        self.arm, self.args, self.aux = arm, args, aux_llm
        self.opts = options(args)
        self.kind = STATEFUL.get(arm)
        self.state, self.seen, self.initial = {}, {}, {}

    def applies(self, m, agent_id):
        return self.arm != "none" and (self.args.who == "all" or agent_id == m.chair)

    def _problem(self, m, what):
        m.problems.append({"t": m.t + 1, "what": what})

    # ---- before the meeting: the state arms initialise one state per participant ----
    def start(self, m):
        if not self.kind:
            return
        for agent_id in dict.fromkeys(m.order):
            if not self.applies(m, agent_id):
                continue
            others = tom_prompts.others(m.s, agent_id)
            schema = belief.schema(self.kind, others, self.opts)
            raw = m.side_call(
                self.aux, tom_prompts.state_init(m.s, agent_id, self.opts, self.kind, schema),
                self.args.belief_max_tokens, _temperature(self.args.belief_temperature))
            state, repairs = belief.normalise(raw, None, self.kind, others, self.opts,
                                              self.args.list_cap)
            for r in repairs:
                self._problem(m, "state at the start repaired: " + r)
            self.state[agent_id], self.seen[agent_id] = state, 0
            self.initial[agent_id] = {"name": m.names[agent_id], "state": state,
                                      "raw": raw, "repairs": repairs,
                                      "items": belief.size(state)}

    # ---- before a turn ----
    def before(self, m, agent_id, kind):
        """-> (instruction or None, {"tom": {...}} or {}). kind: "speak" | "settle"."""
        if not self.applies(m, agent_id):
            return None, {}
        if kind == "settle" and self.args.no_settle_scaffold:
            return None, {}
        s, arm, opts = m.s, self.arm, self.opts
        info = {"arm": arm}
        if arm == "basic":
            instruction = tom_prompts.basic(s, agent_id, opts)
        elif arm == "cot":
            instruction = tom_prompts.cot(s, agent_id, opts)
        elif arm == "tom_coach":
            raw = m.side_call(
                self.aux, tom_prompts.coach(s, agent_id, m.revealed, m.transcript, opts),
                self.args.coach_max_tokens, _temperature(self.args.coach_temperature))
            note = meeting.clean_text(raw, 2400)
            if not note:
                self._problem(m, "the coach wrote nothing")
                note = "(no note this turn)"
            info.update(note=note, note_words=len(note.split()),
                        sections=coach_sections(note, opts))
            instruction = tom_prompts.tom_with_note(s, agent_id, opts, note)
        else:
            others = tom_prompts.others(s, agent_id)
            new = m.transcript[self.seen[agent_id]:]
            info["new_messages"] = len(new)
            if new:
                raw = m.side_call(
                    self.aux,
                    tom_prompts.state_update(s, agent_id, opts, self.kind,
                                             belief.schema(self.kind, others, opts),
                                             self.state[agent_id], new),
                    self.args.belief_max_tokens,
                    _temperature(self.args.belief_temperature))
                state, repairs = belief.normalise(raw, self.state[agent_id], self.kind,
                                                  others, opts, self.args.list_cap)
                for r in repairs:
                    self._problem(m, "state update repaired: " + r)
                self.state[agent_id], self.seen[agent_id] = state, len(m.transcript)
                info.update(update_raw=raw, repairs=repairs)
            state = self.state[agent_id]
            info.update(state=copy.deepcopy(state), state_items=belief.size(state))
            rendered = belief.render(state, self.kind)
            instruction = tom_prompts.tom_with_state(s, agent_id, opts, rendered) \
                if self.kind == "tom" else \
                tom_prompts.cot_with_state(s, agent_id, opts, rendered)
        return instruction, {"tom": info}
