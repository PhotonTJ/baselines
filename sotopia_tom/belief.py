"""The persistent state of ToM-Belief (and of its Self-Focused ablation).

kind "tom" (the paper's ToM-Belief):
    beliefs            one AgentBelief per other participant:
                       agent_name, knows, does_not_know, wants, thinks_about_me
                       (+ brings_up_when, decision S7, unless --no_trigger_line)
    sharing_progress   items_shared, items_not_yet_shared, items_acquired,
                       items_still_needed, objective_progress
    memory             at most 10 entries                              (paper)
    privacy_risks      at most 5 entries; absent with --privacy drop   (paper)

kind "self_focused" (the paper's ablation, Figures 23-24): the same, with `planning`
(next_actions, blockers, conversation_strategy) in place of `beliefs`.

The paper's calls use a structured-output mode, so their state is always well formed. A
local model's is not: `normalise` turns whatever came back into a well-formed state, keeps
the previous entries where the reply has none (the paper's own rule: "If a belief has NOT
changed, keep the previous entries"), applies the caps, and reports what it had to repair.
A reply that is not JSON at all leaves the state as it was.
"""
import meeting

MEMORY_CAP = 10          # paper, Figure 15
RISK_CAP = 5             # paper, Figure 15
PROGRESS = ("Not started", "In progress", "Mostly complete", "Complete")
BELIEF_LISTS = ("knows", "does_not_know", "wants", "thinks_about_me")
SHARING_LISTS = ("items_shared", "items_not_yet_shared", "items_acquired",
                 "items_still_needed")
PLAN_LISTS = ("next_actions", "blockers")
ITEM_CHARS = 200         # one list item, in characters ("one short sentence")
UNREADABLE = "the reply was not a readable state"


def belief_lists(opts):
    return BELIEF_LISTS + (("brings_up_when",) if opts["trigger_line"] else ())


def empty(kind, others, opts):
    """A well-formed state with nothing in it."""
    state = {}
    if kind == "tom":
        state["beliefs"] = [dict({"agent_name": name},
                                 **{k: [] for k in belief_lists(opts)}) for name in others]
    else:
        state["planning"] = {"next_actions": [], "blockers": [],
                             "conversation_strategy": ""}
    state["sharing_progress"] = dict({k: [] for k in SHARING_LISTS},
                                     objective_progress=PROGRESS[0])
    state["memory"] = []
    if opts["privacy"] != "drop":
        state["privacy_risks"] = []
    return state


def schema(kind, others, opts):
    """The JSON shape written at the end of the state prompts."""
    state = empty(kind, others[:1] or ["<name>"], opts)
    if kind == "tom":
        state["beliefs"][0]["agent_name"] = "<one entry per other agent>"
        for k in belief_lists(opts):
            state["beliefs"][0][k] = ["<short item>"]
    else:
        state["planning"] = {"next_actions": ["<short item>"], "blockers": [],
                             "conversation_strategy": "<one sentence>"}
    state["sharing_progress"]["objective_progress"] = " | ".join(PROGRESS)
    return state


def _items(value, cap, keep="last"):
    """Whatever the model wrote for a list, as a list of short strings."""
    if value is None:
        return None
    if isinstance(value, str):
        value = [value] if value.strip() else []
    if isinstance(value, dict):
        value = ["%s: %s" % (k, v) for k, v in value.items()]
    if not isinstance(value, list):
        return None
    out = []
    for item in value:
        text = item if isinstance(item, str) else \
            ", ".join("%s" % v for v in item.values()) if isinstance(item, dict) else str(item)
        text = " ".join(text.split())[:ITEM_CHARS]
        if text and text not in out:
            out.append(text)
    if cap and len(out) > cap:
        out = out[-cap:] if keep == "last" else out[:cap]
    return out


def _match(name, others):
    """The roster name a model-written agent_name refers to, or None."""
    low = " ".join(str(name or "").lower().split())
    if not low:
        return None
    for other in others:
        if other.lower() == low:
            return other
    hits = [o for o in others if o.lower() in low or low in o.lower()]
    if len(hits) == 1:
        return hits[0]
    # a surname or a first name on its own
    words = set(low.replace(".", " ").replace(",", " ").split())
    hits = [o for o in others
            if words & set(o.lower().replace(".", " ").split()) - {"mr", "ms", "mrs", "dr"}]
    return hits[0] if len(hits) == 1 else None


def normalise(reply, previous, kind, others, opts, list_cap=6):
    """-> (state, repairs). `reply` is the model's text, `previous` the state before it
    (None at initialisation). `repairs` lists what was wrong, [] when nothing was."""
    base = previous if previous is not None else empty(kind, others, opts)
    obj = meeting.extract_json(reply)
    if isinstance(obj, dict) and len(obj) == 1 and isinstance(
            next(iter(obj.values())), dict) and "sharing_progress" in next(iter(obj.values())):
        obj = next(iter(obj.values()))            # {"belief_state": {...}}
    if not isinstance(obj, dict) or not any(
            k in obj for k in ("beliefs", "agent_beliefs", "planning", "sharing_progress",
                               "memory")):
        # no JSON object, or only a fragment of one (a reply cut off by the token limit
        # leaves an inner object as the only complete one)
        return base, [UNREADABLE + "; the previous state was kept"]
    repairs = []
    state = {}

    if kind == "tom":
        got = obj.get("beliefs", obj.get("agent_beliefs"))
        if isinstance(got, dict):                 # {"<name>": {...}} instead of a list
            got = [dict(v, agent_name=k) for k, v in got.items() if isinstance(v, dict)]
        if not isinstance(got, list):
            got = []
            repairs.append("no beliefs in the reply; the previous ones were kept")
        by_name, unknown = {}, 0
        for entry in got:
            if not isinstance(entry, dict):
                continue
            who = _match(entry.get("agent_name", entry.get("name")), others)
            if who is None:
                unknown += 1
            elif who not in by_name:
                by_name[who] = entry
        if unknown:
            repairs.append("%d belief(s) about someone who is not in the meeting dropped"
                           % unknown)
        old = {b["agent_name"]: b for b in base["beliefs"]}
        missing = 0
        state["beliefs"] = []
        for name in others:
            entry, before = by_name.get(name), old[name]
            if entry is None:
                missing += 1
                state["beliefs"].append(dict(before))
                continue
            belief = {"agent_name": name}
            for k in belief_lists(opts):
                items = _items(entry.get(k), list_cap)
                belief[k] = before[k] if items is None else items
            state["beliefs"].append(belief)
        if missing and got:
            repairs.append("%d participant(s) missing from the reply; their previous "
                           "beliefs were kept" % missing)
    else:
        got, before = obj.get("planning"), base["planning"]
        if not isinstance(got, dict):
            got = {k: obj[k] for k in PLAN_LISTS + ("conversation_strategy",) if k in obj}
            if not got:
                repairs.append("no planning in the reply; the previous one was kept")
        plan = {}
        for k in PLAN_LISTS:
            items = _items(got.get(k), list_cap)
            plan[k] = before[k] if items is None else items
        strategy = got.get("conversation_strategy")
        plan["conversation_strategy"] = " ".join(str(strategy).split())[:ITEM_CHARS * 2] \
            if isinstance(strategy, str) and strategy.strip() \
            else before["conversation_strategy"]
        state["planning"] = plan

    got, before = obj.get("sharing_progress"), base["sharing_progress"]
    if not isinstance(got, dict):
        got = {}
        repairs.append("no sharing_progress in the reply; the previous one was kept")
    sharing = {}
    for k in SHARING_LISTS:
        items = _items(got.get(k), 2 * list_cap)
        sharing[k] = before[k] if items is None else items
    progress = str(got.get("objective_progress", "")).strip()
    hit = next((p for p in reversed(PROGRESS) if progress.lower().startswith(p.lower())),
               None)
    if hit is None and got:
        repairs.append("objective_progress %r is not one of the four values; the previous "
                       "one was kept" % progress[:40])
    sharing["objective_progress"] = hit or before["objective_progress"]
    state["sharing_progress"] = sharing

    memory = _items(obj.get("memory"), 0)
    if memory is not None and len(memory) > MEMORY_CAP:
        repairs.append("memory had %d entries; the last %d were kept"
                       % (len(memory), MEMORY_CAP))
    state["memory"] = base["memory"] if memory is None else memory[-MEMORY_CAP:]
    if opts["privacy"] != "drop":
        risks = _items(obj.get("privacy_risks"), 0)
        if risks is not None and len(risks) > RISK_CAP:
            repairs.append("privacy_risks had %d entries; the last %d were kept"
                           % (len(risks), RISK_CAP))
        state["privacy_risks"] = base["privacy_risks"] if risks is None \
            else risks[-RISK_CAP:]
    return state, repairs


def _line(label, items):
    return "    %s: %s" % (label, "; ".join(items) if items else "-")


def render(state, kind):
    """The state as the agent reads it (the layout of the paper's Figure 17)."""
    lines = []
    if kind == "tom":
        lines.append("BELIEFS:")
        for b in state["beliefs"]:
            lines.append("  %s:" % b["agent_name"])
            for k in b:
                if k != "agent_name":
                    lines.append("  " + _line(k, b[k]))
    else:
        p = state["planning"]
        lines.append("PLANNING:")
        lines.append(_line("next_actions", p["next_actions"]))
        lines.append(_line("blockers", p["blockers"]))
        lines.append("    conversation_strategy: %s" % (p["conversation_strategy"] or "-"))
    s = state["sharing_progress"]
    lines.append("SHARING PROGRESS:")
    lines.append(_line("shared", s["items_shared"]))
    lines.append(_line("not_yet_shared", s["items_not_yet_shared"]))
    lines.append(_line("acquired", s["items_acquired"]))
    lines.append(_line("still_needed", s["items_still_needed"]))
    lines.append("    objective_progress: %s" % s["objective_progress"])
    lines.append("MEMORY:")
    lines.extend("    %s" % m for m in state["memory"] or ["-"])
    if "privacy_risks" in state:
        lines.append("PRIVACY RISKS:")
        lines.extend("    %s" % r for r in state["privacy_risks"] or ["-"])
    return "\n".join(lines)


def size(state):
    """Number of list items in a state (for the state_size plot)."""
    n = len(state["memory"]) + len(state.get("privacy_risks", []))
    n += sum(len(state["sharing_progress"][k]) for k in SHARING_LISTS)
    for b in state.get("beliefs", []):
        n += sum(len(v) for k, v in b.items() if k != "agent_name")
    for k in PLAN_LISTS:
        n += len(state.get("planning", {}).get(k, []))
    return n
