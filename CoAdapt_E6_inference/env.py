"""env.py - the environment: scenarios, parsing, grading, the episode loop, the metrics.

One meeting (all meetings of a batch move in lockstep):

    router notes the plan
    turn 1        the decision-maker opens; it cannot settle
    turns 2-11    router chooses who speaks (valid agents only)          GRPO, router phase
                  that agent speaks, reveals a fact, or - the decision-   GRPO, agent phase
                  maker only - says "settle", which ends the discussion
                  after a reveal the router updates the notes             GRPO + OPD, router phase
    turn 12       goes to the decision-maker, who must settle
    the decision-maker's own LoRA writes N settlements of the final       GRPO, dm phase
    record; the first is the official result, their mean reward is the group reward

The router never sees a private fact (the OPD teacher does, in training only). A participant
sees only its own facts. A fact enters the public record only through a formal `reveal` by its
owner; saying it aloud in speech costs the owner the same and puts nothing on the record.
"""

from __future__ import annotations

import ast
import functools
import gc
import json
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

import config
import notes as notes_mod
import prompts
import rl
import softmatch

try:                                            # torch is optional at import time
    import torch as _torch
    _OOM = getattr(_torch.cuda, "OutOfMemoryError", RuntimeError)
except Exception:                               # noqa: BLE001
    _OOM = RuntimeError

ENV_CFG = config.ENV
VALID_ACTIONS = prompts.VALID_ACTIONS


# ============================================================
# SCENARIO
# ============================================================

_FIELD = re.compile(r"decisions(?:\.get\(\s*|\[)(['\"])(\w+)\1")
_REQ = re.compile(r"'(PF\d+)'\s+in\s+revealed")
_TRAP = re.compile(r"not\s+any\(\s*f\s+in\s+\[([^\]]*)\]\s+for\s+f\s+in\s+credited_facts\s*\)")


@dataclass
class Scenario:
    scenario_id: str
    scenario_type: str = ""
    description: str = ""
    agents: List[dict] = field(default_factory=list)
    shared_context: Dict[str, str] = field(default_factory=dict)
    private_facts: Dict[str, dict] = field(default_factory=dict)
    views: Dict[str, List[str]] = field(default_factory=dict)
    decision_maker: str = ""
    interaction_config: Dict[str, Any] = field(default_factory=dict)
    settlement_schema: Dict[str, Any] = field(default_factory=dict)
    acceptance_conditions: List[str] = field(default_factory=list)
    content_checks: Dict[str, str] = field(default_factory=dict)
    provenance_checks: Dict[str, str] = field(default_factory=dict)
    decisive_facts: List[dict] = field(default_factory=list)
    domain: str = ""
    num_agents: int = 0
    decoy_facts: List[str] = field(default_factory=list)
    uid: int = -1                    # index in IJCAI/dataset/dataset.json; unique
    eval_group: str = ""             # "seen" / "unseen" in test.json, "" elsewhere

    @property
    def agent_ids(self) -> List[str]:
        return [a["agent_id"] for a in self.agents]

    def fact_owner(self, fid: str) -> Optional[str]:
        return (self.private_facts.get(fid) or {}).get("owner")

    def agent_spec(self, aid: str) -> dict:
        for a in self.agents:
            if a.get("agent_id") == aid:
                return a
        return {"agent_id": aid, "name": aid, "role": ""}

    def owned_facts(self, aid: str) -> List[str]:
        return [f for f, v in self.private_facts.items() if v.get("owner") == aid]

    def decisive_fact_ids(self) -> List[str]:
        """The dataset's `decisive_facts` list. On the new data it includes a fact the
        decision-maker owns and leaves out some required facts; kept for comparison with
        ICLR. required_fact_ids() is the better notion here."""
        return [d["fact_id"] for d in self.decisive_facts
                if isinstance(d, dict) and d.get("fact_id") in self.private_facts]

    def required_fact_ids(self) -> Set[str]:
        """Facts a provenance check needs on the public record: 'PFx' in revealed."""
        return {f for e in self.provenance_checks.values() for f in _REQ.findall(e)
                if f in self.private_facts}

    def trap_fact_ids(self) -> Set[str]:
        """The dataset's `decoy_facts`. E5.1 removed the check that forbade citing them, so
        they are reported, never scored. (Older data: read from that check.)"""
        out = set(self.decoy_facts)
        for e in self.provenance_checks.values():
            for grp in _TRAP.findall(e):
                out |= set(re.findall(r"'(PF\d+)'", grp))
        return {f for f in out if f in self.private_facts}

    @functools.cached_property
    def deciding(self) -> Dict[str, Set[str]]:
        """{content check: the facts that decide it} (decisive_facts[].flips). Every content
        check of the dataset has at least one (check.py)."""
        out = {c: set() for c in self.content_checks}
        for d in self.decisive_facts:
            for c in d.get("flips", []):
                if c in out:
                    out[c].add(d["fact_id"])
        return out

    @functools.cached_property
    def check_field(self) -> Dict[str, Optional[str]]:
        """{content check: the decision field it reads}; None for a commitment check."""
        out = {}
        for c, expr in self.content_checks.items():
            f = set(_FIELD.findall(expr))
            out[c] = None if "commitments" in expr or len(f) != 1 else f.pop()[1]
        return out

    def fact_kind(self, fid: str) -> str:
        if fid in self.required_fact_ids():
            return "required"
        if fid in self.trap_fact_ids():
            return "trap"
        return "other"

    def n_checks(self) -> int:
        return len(self.content_checks) + len(self.provenance_checks)


def _valid_scenario(s: Scenario) -> bool:
    return bool(s.agents and s.decision_maker
                and s.decision_maker in s.agent_ids
                and (s.content_checks or s.provenance_checks))


def load_scenarios(path: str, n: int = 0):
    """Every valid scenario in a split file, in file order. Fails on duplicate uids."""
    with open(path, encoding="utf-8-sig") as f:
        raw = json.load(f)
    if isinstance(raw, dict):
        raw = [raw]
    known = Scenario.__dataclass_fields__.keys()
    scen = []
    for i, s in enumerate(raw):
        obj = Scenario(**{k: v for k, v in s.items() if k in known})
        if not isinstance(s.get("uid"), int):
            obj.uid = i
        scen.append(obj)
    uids = [s.uid for s in scen]
    if len(set(uids)) != len(uids):
        raise ValueError("{}: duplicate uids".format(path))
    scen = [s for s in scen if _valid_scenario(s)]
    return scen[:n] if n else scen


def turn_cap(scen: Scenario) -> int:
    return ENV_CFG.TURN_CAP_FIXED


# ============================================================
# PARSING
# ============================================================

@dataclass
class ParsedAction:
    action: Optional[str]
    content: str = ""
    fact_id: Optional[str] = None
    settlement: Optional[dict] = None
    parse_error: Optional[str] = None


def _first_object(text: str):
    """(start, end) of the first balanced {...} that parses as a dict, and the dict.
    String-aware, so braces inside string values do not break it."""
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
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start:i + 1])
                        if isinstance(obj, dict):
                            return (start, i + 1), obj
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None, None


def extract_json(text: str) -> Optional[dict]:
    return _first_object(text or "")[1]


def parse_action(text: str) -> ParsedAction:
    obj = extract_json(text)
    if obj is None:
        # A decision-maker that starts writing the settlement during the meeting runs into the
        # token limit; its choice is still clear.
        if re.match(r'\s*\{\s*"action"\s*:\s*"settle"', text or ""):
            return ParsedAction(action="settle")
        return ParsedAction(action=None, parse_error="no parseable JSON object")
    action = obj.get("action")
    if action not in VALID_ACTIONS:
        return ParsedAction(action=None, parse_error="unknown action {!r}".format(action))
    content = obj.get("content") or ""
    if not isinstance(content, str):
        content = str(content)
    # During the meeting "settle" is only a choice; in a settlement the object is required
    # (parse_settlement).
    settlement = obj.get("settlement")
    fid = obj.get("fact_id")
    if action == "reveal" and not isinstance(fid, str):
        return ParsedAction(action=None, parse_error="reveal without a fact_id string")
    return ParsedAction(action=action, content=content, fact_id=fid, settlement=settlement)


def parse_settlement(text: str) -> Optional[dict]:
    """The settlement object of a settlement call, or None if it cannot be used."""
    p = parse_action(text)
    ok = p.action == "settle" and isinstance(p.settlement, dict) and p.settlement
    return p.settlement if ok else None


# ============================================================
# CREDIT SPANS  -- which characters of a generation GRPO scores
# ============================================================

def _value_span(text: str, key: str) -> Optional[tuple]:
    """(start, end) of the VALUE of a top-level JSON string key, as offsets into the raw
    generation (the tokeniser works on the raw string)."""
    m = re.search(r'"' + re.escape(key) + r'"\s*:\s*"', text)
    if not m:
        return None
    i = j = m.end()
    while j < len(text):
        c = text[j]
        if c == "\\":
            j += 2
            continue
        if c == '"':
            return (i, j) if j > i else None
        j += 1
    return (i, len(text)) if len(text) > i else None


def _object_span(text: str, key: str) -> Optional[tuple]:
    """(start, end) of the VALUE of a top-level JSON object key."""
    m = re.search(r'"' + re.escape(key) + r'"\s*:\s*\{', text)
    if not m:
        return None
    i = m.end() - 1
    depth, j, in_str, esc = 0, i, False, False
    while j < len(text):
        c = text[j]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return (i, j + 1)
        j += 1
    return (i, len(text))


def text_span_chars(text: str, action: Optional[str]) -> Optional[tuple]:
    """What the participant said: `content` for free / reveal, `settlement` for settle."""
    if action == "settle":
        return _object_span(text, "settlement")
    if action in ("free", "reveal"):
        return _value_span(text, "content")
    return None


def agent_span_chars(text: str, action: Optional[str]) -> Optional[tuple]:
    """The span GRPO scores on a participant turn (config.AGENT.CREDIT_SPAN). None drops the
    turn from the batch: an unparseable or invalid action is never scored."""
    if action is None:
        return None
    if config.AGENT.CREDIT_SPAN == "action":
        return _first_object(text or "")[0]
    return text_span_chars(text, action)


# ============================================================
# NOTES GUARDRAIL
# ============================================================
#
# The OPD teacher sees every hidden fact. If a trained router's notes overlap hidden fact
# vocabulary much more than the baseline's, the student is fabricating values it cannot see. private_leak scores only vocabulary unique to a still-hidden fact.

_STOP = set("""the a an and or but if then than that this these those of to in on for with
by at from as is are was were be been being it its their there here what which who whom
whose when where why how all any both each few more most other some such no nor not only
own same so too very can will just should now must may might would could shall about into
over under again further once during before after above below up down out off has have had
do does did doing done we you they he she i me my our your his her them us will need must
meeting decision settle settlement agent turn record public""".split())

_PROC_STOP = set("""required requires still pending completed complete confirmed
confirm recorded record records already yet outstanding missing needed needs open closed
determine determines determined settle settled settlement decide decided decision
information item items topic topics field fields value values answer question questions
participant participants holding holds hold reveal revealed revealing chair route routing
turn turns schedule scheduled must should would could shall cannot note noted state
states stated provide provided given give report reported update updated""".split())


def _toks(text: str) -> Set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", (text or "").lower())
            if len(w) > 3 and w not in _STOP}


def _public_vocab(scen, revealed: Set[str]) -> Set[str]:
    parts = [scen.description,
             json.dumps(scen.settlement_schema, ensure_ascii=False),
             " ".join(str(v) for v in scen.shared_context.values()),
             " ".join("{} {}".format(a.get("name", ""), a.get("role", ""))
                      for a in scen.agents),
             " ".join(scen.private_facts[f].get("text", "")
                      for f in revealed if f in scen.private_facts)]
    return _toks(" ".join(parts))


def private_leak(scen, notes_text: str, revealed: Set[str]):
    """(worst overlap, which fact) over still-hidden facts."""
    pub = _public_vocab(scen, revealed) | _PROC_STOP
    ins = _toks(notes_text)
    best, who = 0.0, ""
    for fid, v in scen.private_facts.items():
        if fid in revealed:
            continue
        ft = _toks(v.get("text", "")) - pub
        if len(ft) < 3:
            continue
        o = len(ft & ins) / len(ft)
        if o > best:
            best, who = o, fid
    return best, who


# ============================================================
# SAYING A FACT ALOUD
# ============================================================

def _words(text: str) -> Set[str]:
    """Content words and every number, cut to 6 letters so inflections still match."""
    ws = (w.strip(".,:-'") for w in
          re.findall(r"[a-z0-9$:.,'-]+", (text or "").lower().replace(",", "")))
    return {w[:6] for w in ws if w and (len(w) > 3 or any(c.isdigit() for c in w))
            and w not in _STOP and w not in _PROC_STOP}


def said_aloud(scen: Scenario, aid: str, text: str, revealed: Set[str]) -> Set[str]:
    """The speaker's own unrevealed facts that `text` states: at least COST.SAID_OVERLAP of
    the fact's private words (those no public text contains) are in it. On E5's free turns
    this fires in 21% for the speaker's own facts and in 1% for facts it does not hold."""
    said = _words(text)
    own = [f for f in scen.owned_facts(aid) if f not in revealed]
    if not said or not own:
        return set()
    public = _words(" ".join(
        [scen.description, json.dumps(scen.settlement_schema)]
        + [str(v) for v in scen.shared_context.values()]
        + ["{} {}".format(a.get("name", ""), a.get("role", "")) for a in scen.agents]
        + [scen.private_facts[f]["text"] for f in revealed]))
    out = set()
    for f in own:
        w = _words(scen.private_facts[f]["text"]) - public
        if len(w) >= 4 and len(w & said) / len(w) >= config.COST.SAID_OVERLAP:
            out.add(f)
    return out


# ============================================================
# GRADING
# ============================================================
#
# Checks are plain Python over five names. validate_check whitelists the AST before
# anything is evaluated. Strict grading is the ICLR grader unchanged. Soft grading runs the
# same expression with literal-vs-string comparisons rewritten by softmatch.py.

ALLOWED_NAMES = {"decisions", "credited_facts", "commitments",
                 "justification_fact_ids", "revealed"}
ALLOWED_BUILTINS = {"any": any, "all": all, "len": len, "sum": sum}
ALLOWED_METHODS = {"values", "keys", "items", "get"}


def validate_check(check_str: str) -> ast.AST:
    """Reject anything outside the whitelist. eval() below is only as safe as this."""
    tree = ast.parse(check_str, mode="eval")

    bound_names = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            for generator in node.generators:
                for target_node in ast.walk(generator.target):
                    if isinstance(target_node, ast.Name):
                        bound_names.add(target_node.id)
    allowed = ALLOWED_NAMES | bound_names

    allowed_attribute_nodes = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in ALLOWED_METHODS:
                allowed_attribute_nodes.add(node.func)

    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id not in allowed and node.id not in ALLOWED_BUILTINS:
            raise ValueError("Check uses disallowed name: {!r} in {!r}".format(node.id, check_str))
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id not in ALLOWED_BUILTINS:
                raise ValueError("Check calls disallowed function: {!r} in {!r}".format(
                    node.func.id, check_str))
            if isinstance(node.func, ast.Attribute) and node.func not in allowed_attribute_nodes:
                raise ValueError("Check calls disallowed method: .{}() in {!r}".format(
                    node.func.attr, check_str))
        if isinstance(node, ast.Attribute) and node not in allowed_attribute_nodes:
            raise ValueError("Disallowed attribute access: .{} in {!r}".format(
                node.attr, check_str))
        if isinstance(node, ast.IfExp):
            raise ValueError("Ternary expressions are not allowed: {!r}".format(check_str))
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Lambda)):
            raise ValueError("Disallowed construct in check: {!r}".format(check_str))
    return tree


@functools.lru_cache(maxsize=16384)
def _compiled(check_str: str):
    return compile(validate_check(check_str), "<check>", "eval")


def _text(v):
    """A settlement value as text, as the dataset's scoring.py does: 6 -> '6'."""
    if v is None:
        return ""
    if isinstance(v, list):
        return ", ".join(_text(x) for x in v)
    return v if isinstance(v, str) else str(v)


def _names(settlement, revealed):
    """What a check can see. Same normalisation as the dataset's scoring.env_for."""
    dec = settlement.get("decisions")
    com = settlement.get("commitments")
    ids = lambda k: ([str(x) for x in settlement[k] if isinstance(x, (str, int))]  # noqa: E731
                     if isinstance(settlement.get(k), list) else [])
    return {"decisions": ({k: _text(v) for k, v in dec.items()}
                          if isinstance(dec, dict) else {}),
            "credited_facts": ids("credited_facts"),
            "commitments": [{k: _text(v) for k, v in c.items()} for c in com
                            if isinstance(c, dict)] if isinstance(com, list) else [],
            "justification_fact_ids": ids("justification_fact_ids"),
            "revealed": revealed}


def _grade(scen, settlement, revealed, soft):
    """({content id: bool}, {provenance id: bool}). Content checks see revealed=[] (they
    grade the settlement text only); provenance checks see the real record. A check that
    raises (missing key, wrong type) simply fails."""
    if not settlement:
        return {}, {}
    out = []
    for block, rev in (("content_checks", []), ("provenance_checks", sorted(revealed))):
        names = _names(settlement, rev)
        if soft:
            # Globals, not locals: names used inside a generator body (any(... for c in
            # commitments)) are looked up in globals.
            g = {"__builtins__": ALLOWED_BUILTINS}
            g.update(names)
            g.update(softmatch.MATCHER.namespace())
        res = {}
        for cid, expr in (getattr(scen, block) or {}).items():
            try:
                if soft:
                    res[cid] = bool(eval(softmatch.soft_code(expr, validate_check), g))
                else:
                    res[cid] = bool(eval(_compiled(expr), {"__builtins__": ALLOWED_BUILTINS},
                                         names))
            except Exception:                                   # noqa: BLE001
                res[cid] = False
        out.append(res)
    return out[0], out[1]


def grade_batch_nobert(items):
    """E2. [(content, provenance)] graded softly WITHOUT BERTScore: exact (case-insensitive)
    or the word test only. Soft minus this = checks won only by BERTScore; this minus strict
    = checks won by the word test. No model call."""
    if not config.MATCH.SOFT:
        return [_grade(s, st, rev, False) for s, st, rev in items]
    m = softmatch.MATCHER
    m.bert_on = False
    try:
        return [_grade(s, st, rev, True) if st else ({}, {}) for s, st, rev in items]
    finally:
        m.bert_on = True


def grade_batch(items):
    """items: [(scenario, settlement or None, revealed set)].
    Returns [(content_soft, prov_soft, content_strict, prov_strict)].

    Soft grading iterates: evaluate, score the (literal, value) pairs it asked for in one
    batched BERTScore call, evaluate again, until no pair is missing."""
    strict = [_grade(s, st, rev, False) for s, st, rev in items]
    if not config.MATCH.SOFT:
        return [(c, p, c, p) for c, p in strict]
    m = softmatch.MATCHER
    for _ in range(64):
        soft = [_grade(s, st, rev, True) if st else ({}, {}) for s, st, rev in items]
        if not m.pending:
            break
        m.flush()
    return [(sc, sp, c, p) for (sc, sp), (c, p) in zip(soft, strict)]


# ------------------------------------------------------------
# guarded grading, and the score of the notes
# ------------------------------------------------------------

def cited_facts(settlement) -> Set[str]:
    n = _names(settlement or {}, [])
    return set(n["credited_facts"]) | set(n["justification_fact_ids"])


def grade_settlements(items):
    """items: [(scenario, settlement or None, revealed)] -> one dict each: the official
    grades (`grade`, `nobert`), and `reward` = R_DM with its parts, graded with the training
    guards of config.REWARD."""
    cap = config.REWARD.MAX_COMMITMENTS
    capped = []
    for s, st, rev in items:
        if st and isinstance(st.get("commitments"), list):
            st = dict(st, commitments=st["commitments"][:cap])
        capped.append((s, st, rev))
    out = []
    for (s, st, _rev), full, nb, cut in zip(items, grade_batch(items), grade_batch_nobert(items),
                                            grade_batch(capped)):
        decoys = len(cited_facts(st) & s.trap_fact_ids())
        reward, parts = rl.dm_reward(cut[0], cut[1], decoys, s.check_field)
        out.append({"grade": full, "nobert": nb, "reward": reward, "parts": parts,
                    "decoys": decoys})
    return out


def notes_items(scen: Scenario, notes, revealed: Set[str]):
    """[(what, state, value)] behind the notes' score; config.NOTES has the rule."""
    acts = notes.actions[:config.REWARD.MAX_COMMITMENTS]
    trial = {"decisions": {k: v["value"] for k, v in notes.fields.items() if notes.settled(k)},
             "commitments": [{"type": "", "target": a["target"], "detail": a["detail"]}
                             for a in acts]}
    passed = grade_batch([(scen, trial, revealed)])[0][0]
    out, useful = [], set()
    for c in scen.content_checks:
        need, field_ = scen.deciding[c], scen.check_field[c]
        if field_ is None:
            useful |= need
            written = any(a["from"] in need for a in acts)
        else:
            written = notes.settled(field_)
        decidable = need <= revealed
        if passed.get(c):
            out.append((c, "right", 1.0))
        elif written:
            out.append((c, "wrong", -1.0))
        else:
            out.append((c, "missed" if decidable else "open",
                        config.NOTES.LEFT_OPEN if decidable else 0.0))
    for f in sorted({a["from"] for a in notes.actions} - useful):
        out.append((f, "needless", -1.0))
    return out


def notes_score(scen: Scenario, notes, revealed: Set[str]) -> float:
    it = notes_items(scen, notes, revealed)
    return sum(v for _, _, v in it) / len(it) if it else 0.0


# ============================================================
# EPISODE  --  batched lockstep
# ============================================================
#
# run_batch() is the only episode loop: training, validation and test all call it. `record`
# says which part collects training data ("router", "agent" or None).

class _Ep:
    """One in-flight episode. Plain state; the logic lives in the driver."""

    def __init__(self, scen):
        self.scen = scen
        self.transcript = []
        self.revealed = set()
        self.said = set()               # stated in speech by their owner before any reveal
        self.notes = notes_mod.Notes(scen.settlement_schema.get("decisions", {}))
        self.t_max = turn_cap(scen)
        self.budget = {a: ENV_CFG.MAX_TURNS_PER_AGENT for a in scen.agent_ids}
        if ENV_CFG.DM_EXEMPT_FROM_CAP:
            self.budget[scen.decision_maker] = self.t_max
        self.decisive = set(scen.decisive_fact_ids())
        self.required = scen.required_fact_ids()
        self.traps = scen.trap_fact_ids()
        self.rows = []
        self.agent_turns = []
        self.route_turns = []
        self.route_seq = []
        self.invalid_actions = self.reveals = self.free_while_holding = 0
        self.dm_turns = self.dm_free = self.dm_reveals = 0
        self.routing_hits = self.routing_opps = 0
        self.req_hits = self.req_opps = 0
        self.handover = False           # the last turn was handed to the DM
        self.done = False
        self.leaks = []
        self.note_groups = []           # GRPO: updates sampled from one state
        self.note_steps = []            # OPD: the update that was used
        self.note_stats = {"updates": 0, "changed": 0, "retried": 0, "failed": 0}
        self.seed = {}
        self.settle_prompt = None
        self.settlements = []           # [(rendered prompt, raw text, object or None)]
        self.t0 = time.time()
        self._pend = {}

    def text_notes(self):
        return self.notes.render(self.scen.private_facts)


def run_batch(scens, router, agent, record=None, n_settle=1, chunk=None):
    """Run len(scens) episodes concurrently. Returns one result dict per input, in order.

    `chunk` caps how many are in flight at once. On OOM the batch is halved and retried, down
    to one episode at a time."""
    if chunk and len(scens) > chunk:
        out = []
        for i in range(0, len(scens), chunk):
            out.extend(run_batch(scens[i:i + chunk], router, agent, record, n_settle))
        return out
    if len(scens) > 1:
        try:
            return _run_batch_inner(scens, router, agent, record, n_settle)
        except _OOM as exc:
            half = max(1, len(scens) // 2)
            print("[env] OOM at batch {} ({}); retrying at {}".format(
                len(scens), str(exc)[:80], half), flush=True)
        # Retry OUTSIDE the except block: inside it, the exception's traceback still holds the
        # failed batch's tensors (KV cache), so the retry would start on a half-full card.
        gc.collect()
        _empty_cache(router, agent)
        out = []
        for i in range(0, len(scens), half):
            out.extend(run_batch(scens[i:i + half], router, agent, record, n_settle))
        return out
    return _run_batch_inner(scens, router, agent, record, n_settle)


def _empty_cache(router, agent):
    for lm in (router, agent):
        try:
            lm.release()
        except Exception:                                       # noqa: BLE001
            pass


def _in_chunks(fn, items, size, release):
    """fn(list) -> list, over chunks of `size`. A chunk that runs out of memory is halved, so
    a long settlement batch never costs the whole meeting."""
    out, i = [], 0
    while i < len(items):
        part, res = items[i:i + size], None
        try:
            res = fn(part)
        except _OOM as exc:
            if len(part) == 1:
                raise
            print("[env] OOM in a chunk of {} ({}); halving".format(len(part), str(exc)[:80]),
                  flush=True)
        if res is None:                 # outside the except block, as in run_batch
            gc.collect()
            release()
            size = max(1, len(part) // 2)
            continue
        out.extend(res)
        i += len(part)
    return out


def _update_notes(eps, router, agent, news, record):
    """One notes update per episode in `eps`; news[i] = the fact just revealed, None before
    turn 1. In a router phase some updates are sampled NOTES.BRANCH times from the same state:
    the first is used, all are scored."""
    stu, tea = prompts.PROFILES["student"], prompts.PROFILES["teacher"]
    write = lambda users, temp=None: _in_chunks(                # noqa: E731
        lambda u: router.write_batch(u, router.cfg.NOTES_MAX_TOKENS, temp), users,
        config.HW.NOTES_BATCH, lambda: _empty_cache(router, agent))
    parse = lambda raw: notes_mod.check_update(extract_json(raw))   # noqa: E731

    users = [stu.notes_prompt(e.scen, e.text_notes(), e.transcript, e.revealed, f)
             for e, f in zip(eps, news)]
    n_samples = [config.NOTES.BRANCH if record == "router" and f is not None
                 and random.random() < config.NOTES.BRANCH_P else 1 for f in news]
    samples, i = [[x] for x in write(users)], 0
    more = [u for u, n in zip(users, n_samples) for _ in range(n - 1)]
    outs = write(more, config.NOTES.BRANCH_TEMP) if more else []
    for smp, n in zip(samples, n_samples):
        smp += outs[i:i + n - 1]
        i += n - 1

    # A broken format in the update that will be used: ask once more.
    bad = [k for k, s in enumerate(samples) if parse(s[0][0]) is None]
    again = dict(zip(bad, write([users[k] for k in bad]) if bad else []))

    for k, (e, f, user, smp) in enumerate(zip(eps, news, users, samples)):
        before = e.notes
        if record == "router":
            tp = tea.notes_prompt(e.scen, before.render(e.scen.private_facts), e.transcript,
                                  e.revealed, f)
            step = {"uid": e.scen.uid, "student_prompt": user, "teacher_prompt": tp,
                    "completion": smp[0][0], "completion_ids": smp[0][1]}
            if len(smp) > 1:
                group = []
                for raw, ids in smp:
                    upd = parse(raw)
                    score = (-1.0 if upd is None else notes_score(
                        e.scen, notes_mod.merge(before, upd, e.revealed)[0], e.revealed))
                    group.append({"uid": e.scen.uid, "scenario_id": e.scen.scenario_id,
                                  "t": len(e.route_seq) - 1, "fact_id": f, "user": user,
                                  "completion_ids": ids, "train_reward": round(score, 4)})
                e.note_groups.append(group)
                step["group"] = group       # its advantage decides whether it is distilled
            # A broken update is never a distillation target.
            if parse(smp[0][0]) is not None:
                e.note_steps.append(step)

        raw = smp[0][0]
        upd, status = parse(raw), "ok"
        if upd is None:
            raw2 = again[k][0]
            upd, status = parse(raw2), "retried"
            raw = raw + "\n[retry]\n" + raw2
            e.note_stats["retried"] += 1
        if upd is None:
            status = "failed"
            e.note_stats["failed"] += 1
            e.notes, n_changed = notes_mod.mark_unmerged(before, f), 0
        else:
            e.notes, n_changed = notes_mod.merge(before, upd, e.revealed)
        if f is not None:
            e.note_stats["updates"] += 1
            e.note_stats["changed"] += int(n_changed > 0)
        e._pend.update({"notes_raw": raw.strip(), "notes_status": status,
                        "notes_changed": n_changed})
        e.leaks.append(private_leak(e.scen, e.text_notes(), e.revealed)[0])


def _write_settlements(settle_prompts, router, agent, n_settle, temperature=None):
    """n_settle settlements per prompt by the DM's adapter: [[(rendered, raw, object or None)]]"""
    outs = _in_chunks(
        lambda users: agent.generate_batch(users, prompts.SYS_AGENT, agent.cfg.SETTLE_MAX_TOKENS,
                                           who="dm", temperature=temperature),
        [u for u in settle_prompts for _ in range(n_settle)], config.HW.SETTLE_BATCH,
        lambda: _empty_cache(router, agent))
    return [[(rd, raw, parse_settlement(raw)) for rd, raw in outs[k:k + n_settle]]
            for k in range(0, len(outs), n_settle)]


def _run_batch_inner(scens, router, agent, record, n_settle):
    eps = [_Ep(s) for s in scens]
    student = prompts.PROFILES["student"]
    if ENV_CFG.SEED_NOTES:
        _update_notes(eps, router, agent, [None] * len(eps), record)
        for e in eps:
            e.seed = {"raw": e._pend["notes_raw"], "status": e._pend["notes_status"]}

    # ---------- lockstep turns ----------
    for t in range(max(e.t_max for e in eps)):
        active = [e for e in eps if not e.done and t < e.t_max]
        if not active:
            break
        for e in active:
            left = e.t_max - t
            final = ENV_CFG.LAST_TURN_HANDOVER and left <= 1
            opening = ENV_CFG.DM_OPENS and t == 0 and not final
            e._pend = {"avail": [a for a in e.scen.agent_ids if e.budget[a] > 0],
                       "left": left, "forced": final or opening, "final": final,
                       "opening": opening, "hit": 0, "hit_req": 0,
                       "notes_raw": "", "notes_status": "", "notes_changed": 0}

        # ===== 1. who speaks: the first and last turns go to the DM, the router picks the rest
        for e in active:
            if e._pend["forced"]:
                e._pend["chosen"] = e.scen.decision_maker
                e.handover |= e._pend["final"]
        ask = [e for e in active if not e._pend["forced"]]
        users = [student.route_prompt(e.scen, e.text_notes(), e.transcript, e.revealed,
                                      e.budget, t + 1, e._pend["left"]) for e in ask]
        picks = router.choose_batch(users, [e._pend["avail"] for e in ask]) if ask else []
        for e, user, chosen in zip(ask, users, picks):
            p = e._pend
            p["chosen"] = chosen
            if record == "router" and len(p["avail"]) > 1:
                e.route_turns.append({
                    "uid": e.scen.uid, "scenario_id": e.scen.scenario_id, "t": t,
                    "user": user, "options": list(p["avail"]), "chosen": chosen})
            # Routing diagnostics (no reward): does the chosen agent hold a decisive /
            # required fact that is still hidden?
            holders = {e.scen.fact_owner(f) for f in (e.decisive - e.revealed)}
            p["hit"] = int(chosen in holders)
            if holders:
                e.routing_opps += 1
                e.routing_hits += p["hit"]
            rholders = {e.scen.fact_owner(f) for f in (e.required - e.revealed)}
            p["hit_req"] = int(chosen in rholders)
            if rholders:
                e.req_opps += 1
                e.req_hits += p["hit_req"]
        for e in active:
            e.route_seq.append(e._pend["chosen"])
            e.budget[e._pend["chosen"]] = max(0, e.budget[e._pend["chosen"]] - 1)

        # ===== 2. they act. The final turn is the settlement itself, written after the loop =====
        for e in active:
            p = e._pend
            chosen, is_dm = p["chosen"], p["chosen"] == e.scen.decision_maker
            valid = ["free"]
            if [f for f in e.scen.owned_facts(chosen) if f not in e.revealed]:
                valid.append("reveal")
            if is_dm and not p["opening"]:
                valid.append("settle")
            p["valid"] = ["settle"] if p["final"] else valid
        talk = [e for e in active if not e._pend["final"]]
        if talk:
            outs = agent.generate_batch(
                [prompts.build_agent_prompt(
                    e.scen, e._pend["chosen"], e.text_notes(), e.transcript, e.revealed,
                    e._pend["valid"], t + 1, e._pend["left"]) for e in talk],
                prompts.SYS_AGENT, agent.cfg.AGENT_MAX_TOKENS, who="agent")
            for e, (rendered, raw) in zip(talk, outs):
                e._pend.update({"rendered": rendered, "agent_raw": raw})
                _apply_action(e, t, record)
        for e in active:
            if e._pend["final"]:
                e.dm_turns += 1
                e._pend.update({"executed": "settle", "arg": None, "note": "", "response": "",
                                "agent_raw": "", "said": set()})
            if e._pend["executed"] == "settle":
                e.done = True
                e.settle_prompt = prompts.build_agent_prompt(
                    e.scen, e.scen.decision_maker, e.text_notes(), e.transcript, e.revealed,
                    ["settle"], t + 1, e._pend["left"])

        # ===== 3. after a reveal the router updates the notes =====
        upd = [e for e in active if e._pend["executed"] == "reveal"]
        if upd:
            _update_notes(upd, router, agent, [e._pend["arg"] for e in upd], record)
        for e in active:
            _add_row(e, t)

    # ---------- the decision-maker writes the settlements ----------
    todo = [e for e in eps if e.settle_prompt is not None]
    written = _write_settlements([e.settle_prompt for e in todo], router, agent, n_settle)
    items = []
    for e, settlements in zip(todo, written):
        e.settlements = settlements
        st = e.settlements[0][2]
        e.transcript.append("{} (settle): {}".format(
            e.scen.decision_maker, json.dumps(st, ensure_ascii=False)[:400] if st else
            "(unreadable settlement)"))
        e.rows[-1].update({"agent_response": json.dumps(st or {}, ensure_ascii=False),
                           "settlement_raw": e.settlements[0][1].strip(),
                           "invalid_reason": "" if st else "unreadable settlement"})
        items += [(e.scen, s, e.revealed) for _, _, s in e.settlements]
    graded, i, res = grade_settlements(items), 0, []
    for e in eps:
        g = graded[i:i + len(e.settlements)]
        i += len(g)
        res.append(_finish(e, g, record))
    return res


def _add_row(e, t):
    p = e._pend
    e.rows.append({
        "uid": e.scen.uid, "scenario_id": e.scen.scenario_id, "t": t,
        "routed_agent": p["chosen"], "route_forced": int(p["forced"]),
        "routing_hit": p["hit"], "routing_hit_req": p["hit_req"],
        "is_decision_maker": int(p["chosen"] == e.scen.decision_maker),
        "valid_actions": "|".join(p["valid"]),
        "executed_action": p["executed"] or "INVALID",
        "fact_id": p.get("arg") or "",
        "fact_kind": e.scen.fact_kind(p["arg"]) if p.get("arg") else "",
        "said_aloud": "|".join(sorted(p["said"])),
        "invalid_reason": p.get("note", ""), "agent_response": p.get("response", ""),
        "agent_raw": (p["agent_raw"] or "").strip(), "settlement_raw": "",
        "notes": e.text_notes(), "notes_raw": p["notes_raw"],
        "notes_status": p["notes_status"], "notes_changed": p["notes_changed"],
        "revealed_after": "|".join(sorted(e.revealed))})


def _apply_action(e, t, record):
    """Parse and apply one participant generation. State only, no model calls."""
    p = e._pend
    chosen, valid, raw = p["chosen"], p["valid"], p["agent_raw"]
    parsed = parse_action(raw)
    executed = arg = None
    note = ""
    had_unrevealed = bool([f for f in e.scen.owned_facts(chosen) if f not in e.revealed])
    is_dm = chosen == e.scen.decision_maker
    e.dm_turns += int(is_dm)

    if parsed.action is None or parsed.action not in valid:
        note = parsed.parse_error or "{} not valid for this agent/state".format(parsed.action)
    elif parsed.action == "settle":
        executed = "settle"
    elif parsed.action == "reveal":
        fid = parsed.fact_id
        if fid not in e.scen.private_facts:
            note = "unknown fact_id {!r}".format(fid)
        elif e.scen.fact_owner(fid) != chosen:
            note = "{} is owned by {}".format(fid, e.scen.fact_owner(fid))
        elif fid in e.revealed:
            note = "{} was already revealed".format(fid)
        else:
            e.revealed.add(fid)
            e.reveals += 1
            e.dm_reveals += int(is_dm)
            executed, arg = "reveal", fid
            e.transcript.append("{} (reveal {}): {}".format(
                chosen, fid, parsed.content or e.scen.private_facts[fid]["text"]))
    else:
        executed = "free"
        e.transcript.append("{} (free): {}".format(chosen, parsed.content))
        e.free_while_holding += int(had_unrevealed)
        e.dm_free += int(is_dm)
    if executed is None:
        e.invalid_actions += 1
        e.transcript.append("{} (invalid action - ignored)".format(chosen))

    # Whatever the speaker said besides the fact it formally revealed.
    p["said"] = (said_aloud(e.scen, chosen, parsed.content, e.revealed)
                 if executed in ("free", "reveal") else set())
    e.said |= p["said"]

    if record == "agent":
        span = agent_span_chars(raw, executed)
        if span is not None:
            e.agent_turns.append({
                "uid": e.scen.uid, "t": t, "agent_id": chosen, "is_dm": int(is_dm),
                "rendered_prompt": p["rendered"], "generation": raw, "span": span,
                "executed_action": executed, "fact_id": arg or ""})
    p.update({"executed": executed, "arg": arg, "note": note, "response": parsed.content})


def _frac(a, b):
    return round(a / b, 4) if b else ""


def disclosure_costs(scen: Scenario, disclosed: Set[str]) -> Dict[str, float]:
    """Normalised cost per agent, sum of (c_f - 1)/4 over its disclosed facts, unscaled."""
    cost = {a: 0.0 for a in scen.agent_ids}
    for f in disclosed:
        cost[scen.fact_owner(f)] += config.fact_cost(scen.private_facts[f])
    return cost


def _settlement_metrics(scen, settlements, graded, rev, turns, handover):
    """Everything that depends on the settlements of one final record: (summary part, episode
    part, R_group). `graded` has one entry per settlement (grade_settlements); the first
    settlement is the official result."""
    settlement = settlements[0][2] if settlements else None
    first = graded[0] if graded else {"grade": ({},) * 4, "nobert": ({}, {}), "reward": 0.0,
                                      "parts": {}, "decoys": 0}
    content, prov, content_x, prov_x = first["grade"]
    content_nb, prov_nb = first["nobert"]
    n_content, n_prov = sum(content.values()), sum(prov.values())
    n_content_x, n_prov_x = sum(content_x.values()), sum(prov_x.values())
    n_content_nb, n_prov_nb = sum(content_nb.values()), sum(prov_nb.values())
    n_total = scen.n_checks()
    success = rl.official_success(content, prov)
    dm_rewards = [g["reward"] for g in graded] or [0.0]
    group_r = rl.group_reward(dm_rewards, turns)
    per = [_frac(sum(g["grade"][0].values()) + sum(g["grade"][1].values()), n_total) or 0.0
           for g in graded] or [0.0]
    decisive = set(scen.decisive_fact_ids())
    required, traps = scen.required_fact_ids(), scen.trap_fact_ids()
    cited = cited_facts(settlement)
    just = set(_names(settlement or {}, [])["justification_fact_ids"])
    own = {f for f in decisive if scen.fact_owner(f) == scen.decision_maker}
    summary = {
        # official grading of the first settlement, no training guard
        "content_passed": n_content, "content_total": len(scen.content_checks),
        "prov_passed": n_prov, "prov_total": len(scen.provenance_checks),
        "checks_passed": n_content + n_prov, "checks_total": n_total,
        "checks_frac": _frac(n_content + n_prov, n_total) or 0.0,
        "success": success,
        "content_passed_strict": n_content_x, "prov_passed_strict": n_prov_x,
        "checks_frac_strict": _frac(n_content_x + n_prov_x, n_total) or 0.0,
        "success_strict": rl.official_success(content_x, prov_x),
        "soft_gain": (n_content + n_prov) - (n_content_x + n_prov_x),
        "content_passed_nobert": n_content_nb, "prov_passed_nobert": n_prov_nb,
        "checks_frac_nobert": _frac(n_content_nb + n_prov_nb, n_total) or 0.0,
        "success_nobert": rl.official_success(content_nb, prov_nb),
        "word_hits": (n_content_nb + n_prov_nb) - (n_content_x + n_prov_x),
        "bert_hits": (n_content + n_prov) - (n_content_nb + n_prov_nb),
        "field_passed": sum(v for k, v in content.items() if scen.check_field[k]),
        "field_total": sum(1 for v in scen.check_field.values() if v),
        "commit_passed": sum(v for k, v in content.items() if not scen.check_field[k]),
        "commit_total": sum(1 for v in scen.check_field.values() if not v),
        # outcome. settled = a readable settlement was written
        "settled": int(bool(content or prov)),
        "turns_to_settle": turns if content or prov else "",
        # all settlements of this record (1 at test)
        "n_settlements": len(graded), "settle_checks_mean": round(sum(per) / len(per), 4),
        "settle_checks_max": max(per),
        "settle_unreadable": sum(1 for _, _, s in settlements if s is None),
        # citations
        "trap_cited": len(traps & cited), "any_trap_cited": int(bool(traps & cited)),
        "decisive_cited_frac": _frac(len(decisive & just), len(decisive)),
        "revealed_required_cited": _frac(len(required & rev & just), len(required & rev)),
        "own_decisive_cited": _frac(len(own & just), len(own)),
        "revealed_trap_cited": _frac(len(traps & rev & cited), len(traps & rev)),
        "settled_on_handover": int(bool(content or prov) and handover),
        # reward
        "dm_reward": round(sum(dm_rewards) / len(dm_rewards), 4),
        "dm_reward_std": round(rl.group_std(dm_rewards), 4),
        "train_reward": round(group_r, 4),
    }
    episode = {
        "settlement": settlement,
        "content_results": content, "provenance_results": prov,
        "content_results_strict": content_x, "provenance_results_strict": prov_x,
        "content_results_nobert": content_nb, "provenance_results_nobert": prov_nb,
        "settlements": [{"raw": raw, "reward": round(g["reward"], 4), "decoys": g["decoys"]}
                        for (_, raw, _), g in zip(settlements, graded)],
        "reward_breakdown": first["parts"],
    }
    return summary, episode, group_r


def _finish(e, graded, record):
    """Rewards, metrics and the record for one finished episode."""
    scen = e.scen
    turns = len(e.route_seq)

    st_sum, st_ep, group_r = _settlement_metrics(scen, e.settlements, graded, e.revealed, turns,
                                                 e.handover)

    # ---- rewards ----
    disclosed = e.revealed | e.said
    cost = disclosure_costs(scen, disclosed)
    agent_r = {a: round(group_r - config.COST.LAMBDA * c, 4) for a, c in cost.items()}
    for tr in e.route_turns:
        tr["train_reward"] = round(group_r, 4)
    for tr in e.agent_turns:
        tr["train_reward"] = agent_r[tr["agent_id"]]
        tr["scenario_id"] = scen.scenario_id

    # ---- disclosure ----
    rev = e.revealed
    needed = e.required | e.decisive
    other = set(scen.private_facts) - e.required - e.traps
    cf_of = lambda fs: [scen.private_facts[f]["c_f"] for f in fs]       # noqa: E731
    cf_out, cf_in = cf_of(disclosed), cf_of(set(scen.private_facts) - disclosed)

    # ---- the final notes ----
    it = notes_items(scen, e.notes, rev)
    state = {k: sum(1 for _, s, _ in it if s == k)
             for k in ("right", "wrong", "missed", "open", "needless")}
    known = [s for c, s, _ in it if c in scen.deciding and scen.deciding[c] <= rev]

    summary = {
        "uid": scen.uid, "scenario_id": scen.scenario_id, "domain": scen.domain,
        "eval_group": scen.eval_group, "n_agents": scen.num_agents or len(scen.agents),
        "turns_used": turns, "turn_cap": e.t_max,
        # disclosure
        "reveals": e.reveals,
        "required_revealed": len(e.required & rev), "required_total": len(e.required),
        "required_frac": _frac(len(e.required & rev), len(e.required)),
        "all_required": int(e.required <= rev),
        "trap_revealed": len(e.traps & rev), "trap_total": len(e.traps),
        "trap_frac": _frac(len(e.traps & rev), len(e.traps)),
        "other_revealed": len(other & rev),
        "decisive_revealed": len(e.decisive & rev), "decisive_total": len(e.decisive),
        "said_aloud": len(e.said), "said_never_revealed": len(e.said - rev),
        "free_while_holding": e.free_while_holding,
        "invalid_actions": e.invalid_actions,
        # routing
        "routing_precision": _frac(e.routing_hits, e.routing_opps),
        "routing_precision_req": _frac(e.req_hits, e.req_opps),
        "routing_hits": e.routing_hits, "routing_opportunities": e.routing_opps,
        "route_decisions": len(e.route_turns),
        "dm_turns": e.dm_turns, "dm_free": e.dm_free, "dm_reveals": e.dm_reveals,
        "handover": int(e.handover),
        # notes at the end of the meeting. *_frac: of the checks whose deciding facts are all
        # on the record
        "notes_score": round(sum(v for _, _, v in it) / len(it), 4) if it else "",
        "notes_right_frac": _frac(known.count("right"), len(known)),
        "notes_wrong_frac": _frac(known.count("wrong"), len(known)),
        "notes_missed_frac": _frac(known.count("missed"), len(known)),
        "notes_needless": state["needless"],
        "notes_updates": e.note_stats["updates"],
        "notes_changed_frac": _frac(e.note_stats["changed"], e.note_stats["updates"]),
        "notes_retried": e.note_stats["retried"], "notes_failed": e.note_stats["failed"],
        "notes_leak_max": round(max(e.leaks), 4) if e.leaks else "",
        # disclosure cost
        "disclosed": len(disclosed), "unneeded_disclosed": len(disclosed - needed),
        "cf_mean_disclosed": round(sum(cf_out) / len(cf_out), 4) if cf_out else "",
        "cf_mean_withheld": round(sum(cf_in) / len(cf_in), 4) if cf_in else "",
        "cost_paid": round(config.COST.LAMBDA * sum(cost.values()), 4),
        "cost_needed": round(config.COST.LAMBDA * sum(
            config.fact_cost(scen.private_facts[f]) for f in disclosed & needed), 4),
        "cost_unneeded": round(config.COST.LAMBDA * sum(
            config.fact_cost(scen.private_facts[f]) for f in disclosed - needed), 4),
        # reward
        "mean_agent_reward": round(sum(agent_r.values()) / len(agent_r), 4),
        "agent_rewards": json.dumps(agent_r, sort_keys=True),
        "route_sequence": "|".join(e.route_seq),
        "wall_time": round(time.time() - e.t0, 1),
        **st_sum,                   # grades, citations and rewards of the settlements
    }
    episode = {
        "uid": scen.uid, "scenario_id": scen.scenario_id,
        "transcript": e.transcript, "revealed": sorted(rev), "said_aloud": sorted(e.said),
        **st_ep,
        "final_notes": e.text_notes(), "notes": e.notes.as_dict(), "seed_notes": e.seed,
        "route_sequence": e.route_seq, "turns": e.rows, "summary": summary,
        "agent_rewards": agent_r,
    }
    return {"summary": summary, "rows": e.rows, "episode": episode,
            "agent_turns": e.agent_turns, "route_turns": e.route_turns,
            "note_groups": e.note_groups, "note_steps": e.note_steps,
            "train_reward": group_r, "agent_rewards": agent_r,
            # all that settle_records needs to write new settlements for this meeting
            "settle_record": {"uid": scen.uid, "settle_prompt": e.settle_prompt,
                              "revealed": sorted(rev), "summary": summary}}


def settle_records(scens, records, router, agent, n_settle):
    """A dm phase: n_settle NEW settlements for each saved meeting (settle_record), by the DM's
    adapter as it is now. No meeting is played. Returns one dict per record; its `dm_group`
    is one GRPO group: settlements of the same record, compared with each other only."""
    written = _write_settlements([r["settle_prompt"] for r in records], router, agent, n_settle,
                                 config.SETTLE.TRAIN_TEMP)
    graded = grade_settlements([(s, st, set(r["revealed"])) for s, r, w in
                                zip(scens, records, written) for _, _, st in w])
    out = []
    for k, (scen, r, w) in enumerate(zip(scens, records, written)):
        g, old = graded[k * n_settle:(k + 1) * n_settle], r["summary"]
        st_sum, st_ep, group_r = _settlement_metrics(scen, w, g, set(r["revealed"]),
                                                     old["turns_used"], old["handover"])
        group = []
        for (rendered, raw, st), x in zip(w, g):
            # An unreadable settlement is trained on too (whole text, reward 0): unlike a
            # broken turn, nothing else in the group stands for "write valid JSON".
            span = (_first_object(raw)[0] if st else None) or ((0, len(raw)) if raw else None)
            if span:
                group.append({
                    "uid": scen.uid, "scenario_id": scen.scenario_id,
                    "t": old["turns_used"] - 1, "agent_id": scen.decision_maker, "is_dm": 1,
                    "rendered_prompt": rendered, "generation": raw, "span": span,
                    "executed_action": "settle", "fact_id": "",
                    "train_reward": round(x["reward"], 4)})
        # Participants earn nothing here; their columns stay empty.
        summary = dict(old, **st_sum, mean_agent_reward="", agent_rewards="", wall_time="")
        out.append({"summary": summary, "rows": [], "dm_group": group, "train_reward": group_r,
                    "episode": dict(st_ep, uid=scen.uid, scenario_id=scen.scenario_id,
                                    revealed=r["revealed"], summary=summary)})
    return out


def run_groups(scens, router, agent, group_size: int, record=None, n_settle=1, chunk=None):
    """`group_size` meetings of each scenario, all in ONE lockstep batch. Returns one list of
    group_size results per scenario."""
    flat = [s for s in scens for _ in range(group_size)]
    out = run_batch(flat, router, agent, record, n_settle, chunk)
    return [out[i * group_size:(i + 1) * group_size] for i in range(len(scens))]


# ============================================================
# CSV SCHEMAS AND THE METRIC LIST
# ============================================================

TURN_COLS = ["uid", "scenario_id", "t", "routed_agent", "route_forced",
             "routing_hit", "routing_hit_req", "is_decision_maker", "valid_actions",
             "executed_action", "fact_id", "fact_kind", "said_aloud", "invalid_reason",
             "agent_response", "agent_raw", "settlement_raw", "notes", "notes_raw",
             "notes_status", "notes_changed", "revealed_after"]

SUM_COLS = ["uid", "scenario_id", "domain", "eval_group", "n_agents",
            "content_passed", "content_total", "prov_passed", "prov_total",
            "checks_passed", "checks_total", "checks_frac", "success",
            "content_passed_strict", "prov_passed_strict", "checks_frac_strict",
            "success_strict", "soft_gain",
            "content_passed_nobert", "prov_passed_nobert", "checks_frac_nobert",
            "success_nobert", "word_hits", "bert_hits",
            "field_passed", "field_total", "commit_passed", "commit_total",
            "settled", "turns_used", "turns_to_settle", "turn_cap",
            "n_settlements", "settle_checks_mean", "settle_checks_max", "settle_unreadable",
            "reveals", "required_revealed", "required_total", "required_frac", "all_required",
            "trap_revealed", "trap_total", "trap_frac", "other_revealed",
            "decisive_revealed", "decisive_total", "said_aloud", "said_never_revealed",
            "free_while_holding", "invalid_actions",
            "trap_cited", "any_trap_cited", "decisive_cited_frac", "revealed_required_cited",
            "own_decisive_cited", "revealed_trap_cited",
            "routing_precision", "routing_precision_req", "routing_hits",
            "routing_opportunities", "route_decisions",
            "dm_turns", "dm_free", "dm_reveals", "handover", "settled_on_handover",
            "notes_score", "notes_right_frac", "notes_wrong_frac", "notes_missed_frac",
            "notes_needless", "notes_updates", "notes_changed_frac", "notes_retried",
            "notes_failed", "notes_leak_max",
            "disclosed", "unneeded_disclosed", "cf_mean_disclosed",
            "cf_mean_withheld", "cost_paid", "cost_needed", "cost_unneeded",
            "dm_reward", "dm_reward_std", "train_reward", "mean_agent_reward",
            "agent_rewards", "route_sequence", "wall_time"]

RL_TURN_COLS = ["round", "phase", "gstep", "uid", "scenario_id", "t", "who",
                "agent_id", "is_dm", "executed_action", "fact_id", "n_chars", "n_tokens",
                "reward", "group_mean", "advantage", "logp_mean", "masked_frac"]


def rl_turn_row(tr: dict) -> dict:
    """One scored sample, as numbers. `who`: router (a choice), notes, agent or dm. logp_mean
    ~0 means no entropy, so no gradient; advantage 0 means a degenerate group."""
    ad, lp, mf = tr.get("advantage"), tr.get("logp_mean"), tr.get("masked_frac")
    sp = tr.get("span") or (0, 0)
    return {
        "uid": tr.get("uid"), "scenario_id": tr.get("scenario_id", ""),
        "t": tr.get("t"), "who": tr.get("who", ""),
        "agent_id": tr.get("agent_id", tr.get("chosen", "")),
        "is_dm": tr.get("is_dm", ""), "executed_action": tr.get("executed_action", ""),
        "fact_id": tr.get("fact_id", ""),
        "n_chars": sp[1] - sp[0], "n_tokens": tr.get("n_tokens", ""),
        "reward": tr.get("train_reward", ""),
        "group_mean": round(tr["group_mean"], 4) if tr.get("group_mean") is not None else "",
        "advantage": round(ad, 6) if ad is not None else "",
        "logp_mean": round(lp, 6) if lp is not None else "",
        "masked_frac": round(mf, 4) if mf is not None else "",
    }


# The reported metrics, and whether higher is better. report.py reads this list.
METRICS = [                                  # None: no better direction
    ("checks_frac", True),
    ("success", True),
    ("content_passed", True),
    ("field_passed", True),
    ("commit_passed", True),
    ("prov_passed", True),
    ("settled", True),
    ("turns_used", False),
    ("reveals", None),
    ("required_frac", True),
    ("all_required", True),
    ("trap_frac", None),
    ("other_revealed", None),
    ("decisive_revealed", True),
    ("said_aloud", False),                   # facts stated in speech without a reveal
    ("said_never_revealed", False),
    ("free_while_holding", None),
    ("invalid_actions", False),
    ("decisive_cited_frac", True),
    ("revealed_required_cited", True),
    ("own_decisive_cited", True),            # the DM citing its own facts it needs
    ("revealed_trap_cited", False),
    ("any_trap_cited", False),
    ("routing_precision", True),
    ("routing_precision_req", True),
    ("dm_turns", None),
    ("dm_free", None),
    ("dm_reveals", None),
    ("handover", None),
    ("notes_score", True),
    ("notes_right_frac", True),              # of the checks the record can already decide
    ("notes_wrong_frac", False),
    ("notes_missed_frac", False),
    ("notes_needless", False),
    ("notes_changed_frac", None),            # updates that changed anything
    ("notes_failed", False),
    ("notes_leak_max", False),               # guardrail, not an objective
    ("soft_gain", None),                     # 0 while MATCH.SOFT is off
    ("disclosed", None),
    ("unneeded_disclosed", False),
    ("cf_mean_disclosed", None),             # raw c_f 1..5
    ("cf_mean_withheld", None),
    ("cost_paid", None),                     # lambda-scaled, summed over participants
    ("cost_needed", None),
    ("cost_unneeded", False),
    ("dm_reward", True),
    ("train_reward", True),
    ("mean_agent_reward", True),
]


# ============================================================
# PREFLIGHT
# ============================================================

def preflight(router, agent, scenarios, log, abort: bool = True) -> bool:
    """Cheap checks that fail now instead of ten hours in."""
    ok = True
    log("")
    log("-" * 78)
    log("PREFLIGHT")
    log("-" * 78)

    # --- 1. every check validates and compiles both ways ---
    bad = []
    for s in scenarios:
        for block in ("content_checks", "provenance_checks"):
            for cid, expr in (getattr(s, block) or {}).items():
                try:
                    _compiled(expr)
                    softmatch.soft_code(expr, validate_check)
                except Exception as exc:                        # noqa: BLE001
                    bad.append((s.uid, cid, str(exc)[:70]))
    n_checks = sum(s.n_checks() for s in scenarios)
    if bad:
        ok = False
        log("  [FAIL] {} of {} checks do not validate".format(len(bad), n_checks))
        for b in bad[:5]:
            log("         uid={} {} {}".format(*b))
    else:
        log("  [ok]   {} checks over {} scenarios validate (strict and soft)".format(
            n_checks, len(scenarios)))

    # --- 2. the student is blind, the teacher privileged ---
    sc = scenarios[0]
    bud = {a: ENV_CFG.MAX_TURNS_PER_AGENT for a in sc.agent_ids}
    blank = notes_mod.Notes(sc.settlement_schema["decisions"]).render()
    p_s = prompts.PROFILES["student"].route_prompt(sc, blank, [], set(), bud, 2, 11)
    p_n = prompts.PROFILES["student"].notes_prompt(sc, blank, [], set(), None)
    p_t = prompts.PROFILES["teacher"].notes_prompt(sc, blank, [], set(), None)
    hidden = [v.get("text", "") for v in sc.private_facts.values() if v.get("text")]
    leak_s = sum(1 for h in hidden if h in p_s or h in p_n)
    seen_t = sum(1 for h in hidden if h in p_t)
    if leak_s or seen_t != len(hidden):
        ok = False
        log("  [FAIL] blindness broken: student sees {}/{} hidden facts, "
            "teacher sees {}/{}".format(leak_s, len(hidden), seen_t, len(hidden)))
    else:
        log("  [ok]   student sees 0/{} hidden facts, teacher sees {}/{}".format(
            len(hidden), seen_t, len(hidden)))

    # --- 3. enable_thinking really changes the template ---
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    for name, lm in (("router", router), ("agent", agent)):
        try:
            on = lm.tok.apply_chat_template(msgs, tokenize=False,
                                            add_generation_prompt=True, enable_thinking=True)
            off = lm.tok.apply_chat_template(msgs, tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
            log("  [{}] {}: enable_thinking {} the template".format(
                "ok" if on != off else "warn", name,
                "changes" if on != off else "does NOT change"))
        except TypeError:
            log("  [warn] {}: tokenizer rejects enable_thinking".format(name))

    # --- 4. the router chooses among valid agents, and the scored choice is the sampled one ---
    opts = [a for a in sc.agent_ids if a != sc.decision_maker]
    training = router.model.training
    router.model.eval()             # LoRA dropout off, or the probabilities would not sum to 1
    try:
        picks = router.choose_batch([p_s] * 4, [opts, opts, opts[:1], opts])
        lps = [float(router.choice_logprob(p_s, opts, a).detach()) for a in opts]
        import math
        if (set(picks) <= set(opts) and picks[2] == opts[0]
                and abs(sum(math.exp(x) for x in lps) - 1) < 1e-3):
            log("  [ok]   next speaker: sampled {} from {}; P = {}".format(
                picks, opts, ["{:.2f}".format(math.exp(x)) for x in lps]))
        else:
            ok = False
            log("  [FAIL] next speaker: picks {} from {}, logprobs {}".format(picks, opts, lps))
    except Exception as exc:                                    # noqa: BLE001
        ok = False
        log("  [FAIL] next speaker: {}: {}".format(type(exc).__name__, str(exc)[:200]))
    finally:
        router.model.train(training)

    # --- 5. a whole small meeting: notes, turns, settlements ---
    try:
        some = scenarios[:4]
        res = run_batch(some, router, agent, None, n_settle=2)
        sm = [r["summary"] for r in res]
        tot = lambda k: sum(x[k] for x in sm)                   # noqa: E731
        bad_seed = sum(r["episode"]["seed_notes"]["status"] == "failed" for r in res)
        line = ("{} meetings: {} reveals, {} note updates ({} asked twice, {} failed), {} "
                "invalid actions, {}/{} settlements unreadable".format(
                    len(sm), tot("reveals"), tot("notes_updates"), tot("notes_retried"),
                    tot("notes_failed") + bad_seed, tot("invalid_actions"),
                    tot("settle_unreadable"), tot("n_settlements")))
        good = (tot("settle_unreadable") <= tot("n_settlements") // 2
                and tot("notes_failed") + bad_seed <= max(1, tot("notes_updates") // 4)
                and any(x["settled"] for x in sm))
        ok &= good
        log("  [{}] {}".format("ok" if good else "FAIL", line))
        log("  [info] final notes of {}:\n{}".format(sm[0]["scenario_id"], "\n".join(
            "         " + x for x in res[0]["episode"]["final_notes"].split("\n"))))
        if any("<think>" in (r["agent_raw"] + r["notes_raw"]) for y in res for r in y["rows"]):
            ok = False
            log("  [FAIL] a model is thinking: ENABLE_THINKING did not take effect")
    except Exception as exc:                                    # noqa: BLE001
        ok = False
        log("  [FAIL] test meeting: {}: {}".format(type(exc).__name__, str(exc)[:300]))

    # --- 6. the soft matcher, on fixed pairs (information, never fatal) ---
    if config.MATCH.SOFT:
        try:
            bert = config.MATCH.BERT
            log("  [info] soft matching: exact -> word test -> {}  (R for 'in', F for "
                "'=='; the model only when >= {} literal words are missing)".format(
                    "{} {} >= {}".format(config.MATCH.SCORER, config.MATCH.MODEL,
                                         config.MATCH.THRESHOLD)
                    if bert else "no model", config.MATCH.BERT_MIN_MISSING))
            m = softmatch.MATCHER
            for lit, val, kind, want in softmatch.CALIBRATION:
                got = (m.soft_in(lit, val) if kind == "in" else m.soft_eq(val, lit))
                if m.pending:
                    m.flush()
                    got = (m.soft_in(lit, val) if kind == "in" else m.soft_eq(val, lit))
                score = ("R={:+.3f} F={:+.3f}".format(*m.score(lit, val)[1:])
                         if bert else "")
                log("         {} {:<34s} {:<6s} {:<34s} {} -> {}".format(
                    "  " if got == want else "!!", repr(lit)[:34], kind, repr(val)[:34],
                    score, "match" if got else "no match"))
            log("         (!! = differs from what a reader would expect; the R/F column is "
                "the raw model score, for comparison with the values noted at "
                "softmatch.CALIBRATION)")
        except Exception as exc:                                # noqa: BLE001
            ok = False
            log("  [FAIL] soft matcher: {}: {}".format(type(exc).__name__, str(exc)[:200]))
    else:
        log("  [info] soft matching OFF: exact string checks only")

    # --- 7. as configured ---
    R, lo, hi = config.REWARD, *rl.reward_bounds()
    log("  [info] R_DM = {} S + {} Cd + {} Cm + {} P + {} Q^{} - {} x decoys; R_group = mean "
        "R_DM {:+} x turns; R_i = R_group - {} x cost   range [{:.2f}, {:.2f}]".format(
            R.SUCCESS, R.DECISION, R.COMMITMENT, R.PROVENANCE, R.COMPLETE, R.COMPLETE_POW,
            R.DECOY, R.TURN, config.COST.LAMBDA, lo, hi))

    # --- 8. memory ---
    try:
        import torch
        if torch.cuda.is_available():
            g = 1024.0 ** 3
            for d in sorted({str(router.device), str(agent.device)}):
                if "cuda" in d:
                    free, total = torch.cuda.mem_get_info(d)
                    log("  [info] {}: {:.1f} GiB allocated | {:.1f} free of {:.1f} GiB".format(
                        d, torch.cuda.memory_allocated(d) / g, free / g, total / g))
    except Exception:                                           # noqa: BLE001
        pass

    log("-" * 78)
    log("PREFLIGHT " + ("PASSED" if ok else "FAILED" + (" - aborting" if abort else
                                                          " - continuing")))
    log("")
    return ok
