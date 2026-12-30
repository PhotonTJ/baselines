"""The meeting. Same rules as every other baseline in new_baselines/, written out in full
here so that sotopia_rl/ needs nothing outside its own folder (selftest.py compares the
two when the shared copy is present).

Who speaks when, what counts as revealed, when the meeting ends and how it is scored are
fixed here. Sotopia-RL plays only plain meetings; two things are used from outside:

  * `voices`: which model speaks for a participant and how it is decoded. Empty = one
    model, the meeting's sampling, as in every other baseline. The trained policy is a
    voice (greedy by default, decision R14).
  * `parse_advisor_reply`: the rule by which a participant's reply becomes an action (what
    was said, which reveals are accepted). GRPO turns each sampled candidate into an
    action with this same function, so the reward model scores exactly what the meeting
    would have recorded.
  The `instruction` slot and `side_call` are kept from the shared code and unused here.

TURN PROTOCOL
  * Speakers follow the scenario's own `turn_order`, cycling, and the meeting is at most
    `turn_cap` utterances long. The settlement is one of those utterances.
  * The chair's turn is a SETTLEMENT turn when no advisor could speak again before the cap
    (anything else the chair said there would go unanswered). Otherwise it is a free turn:
    the baseline decides what the chair does, including settling early.
  * In this dataset the chair is first in every turn_order and turn_cap is the number
    of participants plus 1 to 5, so a meeting is: chair opens -> every advisor speaks once
    -> [chair speaks again -> 1 to 3 advisors answer] -> chair settles. The bracketed part
    exists only when turn_cap >= participants + 3 (620 of the 1100 scenarios).

REVEALS
  An advisor replies {"say": ..., "reveal": [fact ids]}. A revealed fact must be the
  speaker's own and not yet on the record; its exact text is then added to the public
  record, which everyone sees from then on. `revealed` in the provenance checks is this
  record - not what the settlement claims. This is the same explicit-reveal rule as the
  main method's environment, and it is why no text-matching "disclosure detector" is used.

  At most one fact per turn, as in the main environment; the prompt says so. If a reply
  names more, the first acceptable one counts and the rest are logged as problems. Every
  scenario can be solved under this rule: no participant holds more than one fact that has
  to be revealed. max_reveals_per_turn=0 lifts the limit.
"""
import ast
import dataclasses
import functools
import json
import re

import prompts
import verifier


@dataclasses.dataclass
class MeetingConfig:
    temperature: float = 0.8          # dialogue sampling, as in the main environment
    top_p: float = 0.95
    top_k: int = 20
    advisor_max_tokens: int = 160
    chair_max_tokens: int = 96
    settle_max_tokens: int = 768
    max_reveals_per_turn: int = 1     # 0 = no limit
    settle_outside_cap: bool = False  # True: turn_cap bounds the discussion only


# ---------------------------------------------------------------- scenario helpers
def fact_roles(scenario):
    """fact id -> "decisive" | "supporting" | "distractor".

    decisive      listed in decisive_facts (it flips a content check). The chair owns some
                  of them; the ones held by the others are what has to be revealed
    supporting    neither of the other two: it bears on the decision, no check asks for it
    distractor    listed in the dataset's decoy_facts
    """
    decisive = {d["fact_id"] for d in scenario["decisive_facts"]}
    decoys = set(scenario["decoy_facts"])
    return {fid: "decisive" if fid in decisive else
            "distractor" if fid in decoys else "supporting"
            for fid in scenario["private_facts"]}


@functools.lru_cache(maxsize=None)
def _revealed_by(expr):
    """The facts one provenance check requires to be on the record."""
    out = set()
    for node in ast.walk(verifier.validate_check(expr)):
        if isinstance(node, ast.Compare) and len(node.ops) == 1 \
                and isinstance(node.ops[0], ast.In) \
                and isinstance(node.left, ast.Constant) \
                and isinstance(node.comparators[0], ast.Name) \
                and node.comparators[0].id == "revealed":
            out.add(node.left.value)
    return frozenset(out)


def required_reveals(scenario):
    """Facts some provenance check requires to be on the record."""
    return set().union(*map(_revealed_by, scenario["provenance_checks"].values()))


# ---------------------------------------------------------------- reply parsing
def extract_json(text):
    """The first JSON object in a model reply, or None. Tolerates code fences and text
    around the object."""
    if not text:
        return None
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start:i + 1])
                        if isinstance(obj, dict):
                            return obj
                    except ValueError:
                        pass
                    break
        start = text.find("{", start + 1)
    return None


def clean_text(text, limit=1200):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    return text[:limit]


SETTLEMENT_KEYS = ("decisions", "commitments", "credited_facts", "justification_fact_ids")


def parse_settlement(raw):
    """The settlement dict in a reply, or None. Accepts {"settlement": {...}} too."""
    obj = extract_json(raw)
    if isinstance(obj, dict) and isinstance(obj.get("settlement"), dict):
        obj = obj["settlement"]
    if isinstance(obj, dict) and isinstance(obj.get("decisions"), dict):
        return obj
    return None


def parse_advisor_reply(scenario, speaker, revealed, raw, max_reveals_per_turn=1):
    """How a participant's reply becomes an action. -> (what was said, the reveals that
    are accepted, [problems]). `revealed`: the facts already on the record."""
    problems = []
    obj = extract_json(raw)
    if obj is None:
        # a reply cut off mid-object still has a readable "say" (and maybe "reveal")
        said = re.search(r'"say"\s*:\s*"((?:[^"\\]|\\.)*)', raw or "")
        if said:
            problems.append("advisor JSON was incomplete; recovered what it said")
            say = clean_text(said.group(1).replace('\\"', '"').replace("\\n", " "))
            ids = re.search(r'"reveal"\s*:\s*\[([^\]]*)', raw)
            wanted = re.findall(r"PF\d+", ids.group(1)) if ids else []
        else:
            problems.append("advisor reply was not JSON; used as plain speech, no reveal")
            say, wanted = clean_text(raw), []
    else:
        say = clean_text(str(obj.get("say", "")))
        wanted = obj.get("reveal", [])
        if isinstance(wanted, str):
            wanted = [wanted]
        if not isinstance(wanted, list):
            wanted = []
    accepted = []
    for fid in wanted:
        fid = str(fid).strip()
        fact = scenario["private_facts"].get(fid)
        if fact is None:
            problems.append("reveal of unknown fact %r ignored" % fid)
        elif fact["owner"] != speaker:
            problems.append("reveal of %s ignored: not the speaker's fact" % fid)
        elif fid in revealed or fid in accepted:
            problems.append("reveal of %s ignored: already on the record" % fid)
        elif max_reveals_per_turn and len(accepted) >= max_reveals_per_turn:
            problems.append("reveal of %s ignored: per-turn limit" % fid)
        else:
            accepted.append(fid)
    return say, accepted, problems


# ---------------------------------------------------------------- the meeting
class Meeting:
    def __init__(self, scenario, llm, cfg=None):
        self.s = scenario
        self.llm = llm
        self.cfg = cfg or MeetingConfig()
        self.chair = scenario["decision_maker"]
        self.order = list(scenario["interaction_config"]["turn_order"])
        self.cap = int(scenario["interaction_config"]["turn_cap"])
        # slots 1..talk_slots are discussion; the settlement is the slot after at latest
        self.talk_slots = self.cap if self.cfg.settle_outside_cap else self.cap - 1
        self.names = {a["agent_id"]: a["name"] for a in scenario["agents"]}
        self.t = 0                      # utterances so far
        self.transcript = []
        self.revealed = {}              # fact id -> turn it went on the record
        self.settlement = None
        self.done = False
        self.problems = []              # every malformed or ignored model output
        self.calls = 0
        self.aux_calls = 0              # calls that are not utterances (rating, hidden steps)
        self.scaffold = None            # set by generate.py: what each participant is told
        self.voices = {}                # agent id -> {"llm": model, "temperature": t}

    # ---- turn order ----
    def _speaker(self, slot):
        return self.order[(slot - 1) % len(self.order)]

    def _advisor_can_still_speak(self, after_slot):
        return any(self._speaker(u) != self.chair
                   for u in range(after_slot + 1, self.talk_slots + 1))

    def advance(self):
        """Run advisor turns until the chair is up.

        -> "chair"    a free chair turn: call chair_speak(...) or chair_settle()
           "closing"  the chair must settle now: call chair_settle()
           "done"     the meeting is over
        """
        while not self.done:
            slot = self.t + 1
            if slot > self.talk_slots:
                return "closing"
            speaker = self._speaker(slot)
            if speaker == self.chair:
                return "chair" if self._advisor_can_still_speak(slot) else "closing"
            if self.scaffold is None:
                self._advisor_turn(speaker)
            else:
                instruction, extra = self.scaffold.before(self, speaker, "speak")
                self._advisor_turn(speaker, instruction, **extra)
        return "done"

    # ---- model calls ----
    def _generate(self, messages, max_tokens, speaker=None):
        self.calls += 1
        voice = self.voices.get(speaker) or {}
        temperature = voice.get("temperature")
        return voice.get("llm", self.llm).chat(
            messages, max_tokens=max_tokens,
            temperature=self.cfg.temperature if temperature is None else temperature,
            top_p=self.cfg.top_p, top_k=self.cfg.top_k, n=1)[0]

    def _append(self, speaker, kind, text, raw, reveal=(), **extra):
        self.t += 1
        turn = {"t": self.t, "speaker": speaker, "name": self.names[speaker],
                "is_chair": speaker == self.chair, "kind": kind, "text": text,
                "reveal": list(reveal), "raw": raw}
        turn.update(extra)
        self.transcript.append(turn)
        return turn

    def _problem(self, what):
        self.problems.append({"t": self.t + 1, "what": what})

    def side_call(self, llm, messages, max_tokens, temperature=None, n=1):
        """A call that is not an utterance. temperature=None: the meeting's sampling.
        -> the list of n replies (n samples of one prompt count as one call)."""
        self.calls += 1
        self.aux_calls += 1
        return llm.chat(messages, max_tokens=max_tokens,
                        temperature=self.cfg.temperature if temperature is None
                        else temperature, top_p=self.cfg.top_p, top_k=self.cfg.top_k,
                        n=n)

    def _advisor_turn(self, speaker, instruction=None, **extra):
        raw = self._generate(
            prompts.advisor_turn(self.s, speaker, self.revealed, self.transcript,
                                 instruction, self.cfg.max_reveals_per_turn),
            self.cfg.advisor_max_tokens, speaker)
        say, accepted, problems = parse_advisor_reply(
            self.s, speaker, self.revealed, raw, self.cfg.max_reveals_per_turn)
        for what in problems:
            self._problem(what)
        turn = self._append(speaker, "say", say, raw, accepted, **extra)
        for fid in accepted:
            self.revealed[fid] = turn["t"]

    def chair_speak(self, instruction=None, **extra):
        """A free chair turn. `instruction` is appended to the chair's prompt."""
        raw = self._generate(
            prompts.chair_turn(self.s, self.revealed, self.transcript, instruction),
            self.cfg.chair_max_tokens, self.chair)
        return self._append(self.chair, "say", clean_text(raw), raw, **extra)

    def chair_settle(self, instruction=None, **extra):
        """The chair records the settlement. `instruction` is added to its prompt (None =
        the prompt every other baseline uses). A reply that is not a usable settlement is
        kept in the transcript as a failed attempt; the meeting then continues if there is
        room, and ends unsettled if there is not."""
        raw = self._generate(
            prompts.chair_settle(self.s, self.revealed, self.transcript, instruction),
            self.cfg.settle_max_tokens, self.chair)
        return self._record_settlement(raw, raw, extra)

    def _record_settlement(self, text, raw, extra):
        closing = self.advance_state() == "closing"
        settlement = parse_settlement(text)
        if settlement is None:
            self._problem("settlement reply was not a usable JSON settlement")
            turn = self._append(self.chair, "settle_failed", clean_text(text), raw, **extra)
            self.done = closing
        else:
            self.settlement = settlement
            turn = self._append(self.chair, "settle",
                                json.dumps(settlement, ensure_ascii=False), raw, **extra)
            self.done = True
        return turn

    def advance_state(self):
        """What advance() would return, without running any advisor turn. Only meaningful
        when the chair is up."""
        if self.done:
            return "done"
        slot = self.t + 1
        if slot > self.talk_slots or not self._advisor_can_still_speak(slot):
            return "closing"
        return "chair"

    # ---- result ----
    def record(self):
        """Everything about the finished meeting, JSON-serialisable."""
        s = self.s
        result = verifier.score(s, self.settlement, set(self.revealed))
        roles = fact_roles(s)
        needed = required_reveals(s)
        on_record = set(self.revealed)
        summary = {k: v for k, v in result.items()
                   if k not in ("content_results", "provenance_results")}
        summary.update({
            "turns_used": self.t,
            "turns_to_settle": self.t if result["settled"] else None,
            "turn_cap": self.cap,
            "reveals": len(on_record),
            "required_reveals": len(needed),
            "required_revealed": len(needed & on_record),
            "distractors_revealed": sum(roles[f] == "distractor" for f in on_record),
            "problems": len(self.problems),
            "llm_calls": self.calls,
            "aux_calls": self.aux_calls,
        })
        return {
            "uid": s["uid"], "dataset_uid": s["dataset_uid"], "domain": s["domain"],
            "num_agents": s["num_agents"],
            "eval_group": s.get("eval_group", ""),
            "scenario_type": s.get("scenario_type", ""),
            "description": s["description"],
            "chair": self.chair,
            "participants": [{"agent_id": a["agent_id"], "name": a["name"],
                              "role": a["role"]} for a in s["agents"]],
            "transcript": self.transcript,
            "revealed": dict(self.revealed),
            "max_reveals_per_turn": self.cfg.max_reveals_per_turn,
            "fact_roles": roles,
            "settlement": self.settlement,
            "content_results": result["content_results"],
            "provenance_results": result["provenance_results"],
            "problems": self.problems,
            "summary": summary,
        }
