"""notes.py - the chair's notes on the meeting. The program keeps the table; the router only
writes CHANGES to it. No torch, no model.

Why (E5): the router rewrote the whole insight every turn, and in 87% of the cases where a
field's deciding fact came out, the text did not change at all. A rewrite can silently fail
(copy itself, break its JSON); a change either names a field and a revealed fact or it does
not, so every failure is visible and logged.

    fields    {field: {"value", "from"}}   from = the revealed fact that sets it, or PLAN
    actions   [{"target", "detail", "from"}]   what the record says someone must do
    ask       one open question to the room
    unmerged  revealed facts whose update failed twice; shown as they are, never lost

A field is SETTLED only if `from` is a fact on the public record. The code decides that, not the
router: anything else is shown as the plan, unconfirmed, and can never replace a settled value.
"""

from __future__ import annotations

import copy
import re

PLAN = "plan"
_EMPTY = {"", "unknown", "tbd", "none", "null", "n/a", "open", "undecided", "not decided"}
_FID = re.compile(r"PF\d+")


def _text(v):
    if isinstance(v, bool) or v is None or isinstance(v, dict):
        return ""
    if isinstance(v, list):
        return ", ".join(x for x in (_text(y) for y in v) if x)
    return " ".join(str(v).split())


class Notes:
    def __init__(self, keys=()):
        self.keys = list(keys)
        self.fields = {}
        self.actions = []
        self.ask = ""
        self.unmerged = []

    def copy(self):
        return copy.deepcopy(self)

    def settled(self, key):
        v = self.fields.get(key)
        return bool(v) and v["from"] != PLAN

    def as_dict(self):
        return {"fields": self.fields, "actions": self.actions, "ask": self.ask,
                "unmerged": self.unmerged}

    def render(self, facts=None):
        """The text every prompt shows. `facts` = scen.private_facts, for unmerged facts only
        (they are on the public record)."""
        out = ["DECISION FIELDS"]
        for k in self.keys:
            v = self.fields.get(k)
            if not v:
                out.append("  {}: UNKNOWN".format(k))
            elif v["from"] == PLAN:
                out.append("  {}: PLAN: {} (unconfirmed)".format(k, v["value"]))
            else:
                out.append("  {}: {}  [settled by {}]".format(k, v["value"], v["from"]))
        out.append("ACTIONS THE RECORD REQUIRES")
        out += ["  - {}: {}  [{}]".format(a["target"], a["detail"], a["from"])
                for a in self.actions] or ["  none yet"]
        still = [k for k in self.keys if not self.settled(k)]
        out.append("STILL OPEN: " + (", ".join(still) if still else "no field"))
        if self.ask:
            out.append("QUESTION TO THE ROOM: " + self.ask)
        if self.unmerged:
            out.append("ON THE RECORD, NOT YET WORKED INTO THESE NOTES")
            out += ["  {}: {}".format(f, ((facts or {}).get(f) or {}).get("text", ""))
                    for f in self.unmerged]
        return "\n".join(out)


def check_update(obj):
    """The router's JSON object -> {"fields": {name: (value, from)}, "actions": [...], "ask"},
    or None if it does not have the asked-for shape (a FORMAT FAILURE: retried, then logged)."""
    if not isinstance(obj, dict) or not ("fields" in obj or "actions" in obj):
        return None
    fields, actions = obj.get("fields") or {}, obj.get("actions") or []
    if not isinstance(fields, dict) or not isinstance(actions, list):
        return None
    f = {}
    for k, v in fields.items():
        val, src = (v.get("value"), v.get("from")) if isinstance(v, dict) else (v, None)
        val = _text(val)
        if val.lower().strip(" .") not in _EMPTY:
            f[str(k)] = (val, _text(src))
    a = []
    for x in actions:
        if isinstance(x, dict):
            t, d = _text(x.get("target")), _text(x.get("detail"))
            if t and d:
                a.append({"target": t, "detail": d, "from": _text(x.get("from"))})
    return {"fields": f, "actions": a, "ask": _text(obj.get("ask"))[:300]}


def merge(notes, upd, revealed, max_actions=2):
    """(new Notes, number of entries that changed). `notes` is not modified."""
    new = notes.copy()
    norm = {k.lower().replace(" ", "_"): k for k in new.keys}

    def source(s):
        return next((f for f in _FID.findall(s) if f in revealed), PLAN)

    changed = 0
    for name, (val, src) in upd["fields"].items():
        k = norm.get(name.lower().strip().replace(" ", "_"))
        if k is None:
            continue
        entry = {"value": val, "from": source(src)}
        if (entry["from"] == PLAN and new.settled(k)) or new.fields.get(k) == entry:
            continue
        new.fields[k] = entry
        changed += 1
    by_fact = {}
    for a in upd["actions"]:
        src = source(a["from"])
        if src != PLAN:                 # an action must come from the public record
            by_fact.setdefault(src, []).append(dict(a, **{"from": src}))
    for src, acts in by_fact.items():   # one fact's actions are replaced as a whole
        acts = acts[:max_actions]
        if [x for x in new.actions if x["from"] == src] != acts:
            new.actions = [x for x in new.actions if x["from"] != src] + acts
            changed += 1
    new.ask = upd["ask"]
    used = {v["from"] for v in new.fields.values()} | {a["from"] for a in new.actions}
    new.unmerged = [f for f in new.unmerged if f not in used]
    return new, changed


def mark_unmerged(notes, fid):
    new = notes.copy()
    if fid and fid not in new.unmerged:
        new.unmerged.append(fid)
    return new
