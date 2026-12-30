"""Checks the data, the meeting rules and everything Sotopia-ToM adds, with a scripted model.

    python selftest.py

About a minute, no GPU, no model download. Run it once after copying the folder and after
any change to the code. It must end with "N of N checks passed".

The last check compares this folder with the shared `common/` package the other baselines
use (split, scores, every participant's prompt, a scripted meeting turn for turn). It is
skipped, with a note, when `common/` is not next to this folder.
"""
import collections
import difflib
import json
import os
import re
import sys

import arms
import belief
import compare
import config
import data
import episode
import info_metrics
import meeting
import oracle
import paper
import prompts
import runlog
import tom_prompts
import verifier
from mock_llm import MockChat

RESULTS = []
LIVE = {}                       # the meeting being played, for the Recorder


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print("%s  %s%s" % ("PASS" if ok else "FAIL", name, ("  - " + detail) if detail else ""),
          flush=True)


_init = meeting.Meeting.__init__


def _tracked_init(self, *a, **k):
    _init(self, *a, **k)
    LIVE["m"] = self


meeting.Meeting.__init__ = _tracked_init


class Recorder:
    """A model wrapper that keeps every call, with what was on the record at that moment."""
    name = "recorder"

    def __init__(self, inner):
        self.inner, self.calls = inner, []

    def chat(self, messages, **kw):
        out = self.inner.chat(messages, **kw)
        self.calls.append({"messages": messages, "reply": out[0],
                           "revealed": set(LIVE["m"].revealed), "kw": kw})
        return out


class Marking:
    """A model whose coach notes and state replies carry the name of the participant they
    were written for, so it can be checked where they end up."""
    name = "marking"

    def __init__(self, inner):
        self.inner = inner

    def chat(self, messages, **kw):
        out = self.inner.chat(messages, **kw)
        system, user = messages[0]["content"], messages[-1]["content"]
        who = re.search(r"AGENT: (.+?) \(", user)
        if who is None or user.startswith("You are "):       # an utterance, not a call
            return out
        tag = "ZZFOR<%s>" % who.group(1)
        if "reasoning coach" in system:
            return ["*RECOMMENDATION*:\n- %s ask for the figures." % tag]
        obj = meeting.extract_json(out[0])
        if isinstance(obj, dict) and "memory" in obj:
            obj["memory"] = (obj["memory"] + [tag])[-belief.MEMORY_CAP:]
            return [json.dumps(obj)]
        return out


def whose(s, messages):
    """The participant a call was made for (agent id), or None."""
    user = messages[-1]["content"]
    m = re.search(r"AGENT: (.+?) \(", user) if not user.startswith("You are ") else None
    for a in s["agents"]:
        if m and m.group(1) == a["name"]:
            return a["agent_id"]
        if not m and user.startswith("You are %s, %s." % (a["name"], a["role"])):
            return a["agent_id"]
    return None


def hidden_material(s, agent_id, revealed, text):
    """Anything in `text` that `agent_id` must not have seen."""
    out = []
    visible = {fact["text"] for fid, fact in s["private_facts"].items()
               if fact["owner"] == agent_id or fid in revealed}
    chair = agent_id == s["decision_maker"]
    for fid, fact in s["private_facts"].items():
        mine = fact["owner"] == agent_id
        if not mine and fid not in revealed and fact["text"] in text:
            out.append("unrevealed %s" % fid)
        if (chair or not mine) and (fact["trigger"] in text or fact["motive"] in text):
            out.append("trigger/motive of %s" % fid)
    secret = list(s["content_checks"].values()) + list(s["provenance_checks"].values()) \
        + list(s["acceptance_conditions"]) + [d["why"] for d in s["decisive_facts"]] \
        + [x["c_f_reason"] for x in s["private_facts"].values()]
    if any(x and x in text and not any(x in seen for seen in visible) for x in secret):
        out.append("part of the answer key")
    return out


def plain_meeting(s, llm, mcfg):
    """The plain meeting of every other baseline, written out."""
    m = meeting.Meeting(s, llm, mcfg)
    while True:
        state = m.advance()
        if state == "done":
            break
        if state == "closing":
            m.chair_settle()
            break
        m.chair_speak()
    return m.record()


def main():
    rows = data.load_all()
    ids = data.split_ids()
    by_uid = {s["uid"]: s for s in rows}
    args = config.defaults()
    mcfg = config.meeting_config(args)
    opts = arms.options(args)

    # ------------------------------------------------------------ data and split
    check("1100 scenarios, 100 per domain",
          len(rows) == 1100 and set(collections.Counter(
              s["domain"] for s in rows).values()) == {100})
    sizes = {k: len(v) for k, v in ids.items()}
    check("split is train 720 / valid 45 / test_seen 135 / test_unseen 200", sizes == {
        "train": 720, "valid": 45, "test_seen": 135, "test_unseen": 200}, str(sizes))
    sha = runlog._file_sha(data.SPLIT_FILE)
    check("data/split.json is the split the other baselines use (sha256)",
          sha == data.SPLIT_SHA256, "found %s" % sha)
    train_domains = {by_uid[u]["domain"] for u in ids["train"] + ids["valid"]}
    check("the two unseen domains never appear in train or valid",
          not train_domains & set(data.UNSEEN_DOMAINS))
    unsolved = []
    for s in rows:
        gold, revealed, _ = oracle.solve(s)
        if not verifier.score(s, gold, revealed)["success"] or \
                verifier.score(s, None, revealed)["checks_frac"] != 0:
            unsolved.append(s["uid"])
    check("every scenario has an answer that passes all of its checks; no settlement "
          "scores 0", not unsolved, str(unsolved[:3]))
    check("the chair speaks first in every scenario, and none of its own facts is needed "
          "on the record",
          all(s["interaction_config"]["turn_order"][0] == s["decision_maker"] and not any(
              s["private_facts"][f]["owner"] == s["decision_maker"]
              for f in meeting.required_reveals(s)) for s in rows))

    # ------------------------------------------------------------ defaults
    check("the defaults are the chosen ones: every participant is prompted (S2), the "
          "privacy sentences are repointed (S4), the trigger line is added (S7), the "
          "strategy is applied at the settlement too (S9), coach and state calls are "
          "sampled like the meeting (S8), one seed (S11)",
          args.who == "all" and args.privacy == "repoint" and not args.no_trigger_line
          and not args.no_settle_scaffold and args.coach_temperature == -1
          and args.belief_temperature == -1 and args.seed == 1
          and args.aux_llm == args.llm, str(config.as_dict(args)))

    # ------------------------------------------------------------ the paper's templates
    bad, combos = [], 0
    for figure in paper.FIGURES:
        base = paper.FIGURES[figure][1].split()
        for role in tom_prompts.ROLES:
            for privacy in ("repoint", "drop"):
                for trig in (True, False):
                    combos += 1
                    try:
                        text = tom_prompts.adapt(figure, role, privacy, trig)
                    except ValueError as e:
                        bad.append(str(e))
                        continue
                    for word in tom_prompts.LEFTOVERS:
                        if word in text:
                            bad.append("%s/%s/%s: %r left" % (figure, role, privacy, word))
                    nums = re.findall(r"^(\d+)\. ", text, re.M)
                    if nums != [str(i + 1) for i in range(len(nums))]:
                        bad.append("%s: steps numbered %s" % (figure, nums))
                    if privacy == "drop" and re.search(
                            r"LEAKAGE|PRIVACY RISK|privacy_risks|privacy risks", text):
                        bad.append("%s/%s: privacy text left with --privacy drop"
                                   % (figure, role))
                    if not trig and re.search(r"BRING UP|brings_up_when|bring up what",
                                              text):
                        bad.append("%s/%s: trigger line left" % (figure, role))
                    # every word that is not the paper's comes from a listed edit
                    allowed = " ".join(" ".join(
                        tom_prompts._resolve(e["new"], role, privacy, trig).split())
                        for e in tom_prompts.EDITS[figure])
                    got = text.split()
                    for op, _, _, j1, j2 in difflib.SequenceMatcher(
                            None, base, got, autojunk=False).get_opcodes():
                        new = " ".join(got[j1:j2])
                        if op in ("insert", "replace") and \
                                new.strip(".,;:") not in allowed and \
                                not re.fullmatch(r"\d\.", new):
                            bad.append("%s/%s: %r is in no edit" % (figure, role, new[:60]))
    check("each of the paper's 8 figures becomes the text sent here by its listed edits "
          "and nothing else (%d figure/role/option combinations): every edit applies "
          "exactly once, no channel, 'leave' or 'MAY/MUST NOT share' wording is left, the "
          "steps are numbered 1..k, and every word that is not the paper's is in an edit"
          % combos, not bad, "; ".join(bad[:3]))

    # ------------------------------------------------------------ the instruction slot
    bad = []
    for s in rows[::7]:
        chair = s["decision_maker"]
        for aid in [a["agent_id"] for a in s["agents"]]:
            for make in (tom_prompts.basic, tom_prompts.cot):
                ins = make(s, aid, opts)
                if aid == chair:
                    pairs = ((prompts.chair_turn(s, {}, [], ins),
                              prompts.chair_turn(s, {}, []), " " + ins),
                             (prompts.chair_settle(s, {}, [], ins),
                              prompts.chair_settle(s, {}, []), " " + ins))
                else:
                    pairs = ((prompts.advisor_turn(s, aid, {}, [], ins),
                              prompts.advisor_turn(s, aid, {}, []), ins + "\n"),)
                for with_ins, without, added in pairs:
                    if with_ins[1]["content"].replace(added, "", 1) != without[1]["content"] \
                            or with_ins[0] != without[0]:
                        bad.append("%s %s" % (s["uid"], aid))
    check("a strategy only ADDS an instruction to a participant's prompt: taking it out "
          "again gives the shared prompt, for the chair's turn, the settlement and the "
          "other participants' turn", not bad, str(bad[:3]))

    # ------------------------------------------------------------ arm none = plain
    diff = []
    for s in rows:
        a = plain_meeting(s, MockChat(seed=5), mcfg)
        b = episode.run_episode(s, MockChat(seed=5), mcfg, "none", args)
        if [(t["speaker"], t["text"], t["reveal"], t["raw"]) for t in a["transcript"]] != \
                [(t["speaker"], t["text"], t["reveal"], t["raw"]) for t in b["transcript"]] \
                or a["summary"] != b["summary"] or b["summary"]["aux_calls"]:
            diff.append(s["uid"])
    check("--arm none is the plain meeting of every other baseline, turn for turn, on all "
          "1100 scenarios, with no extra call", not diff, str(diff[:3]))

    # ------------------------------------------------------------ every arm, everyone
    per_arm = {}
    for arm in arms.ARMS[1:]:
        leaks, over, wrong_calls, wrong_new, unsolved, unscaffolded = [], [], [], [], [], []
        for s in rows:
            rec = Recorder(MockChat(seed=11))
            r = episode.run_episode(s, rec, mcfg, arm, args)
            for call in rec.calls:
                aid = whose(s, call["messages"])
                if aid is None:
                    leaks.append("%s: a call for nobody" % s["uid"])
                    continue
                text = "\n".join(m["content"] for m in call["messages"])
                found = hidden_material(s, aid, call["revealed"], text)
                if found:
                    leaks.append("%s %s: %s" % (s["uid"], aid, found[0]))
            if len(r["transcript"]) > s["interaction_config"]["turn_cap"]:
                over.append(s["uid"])
            if any(not t.get("tom") for t in r["transcript"]):
                unscaffolded.append(s["uid"])
            turns, n = r["transcript"], s["num_agents"]
            expected = len(turns) * arms.EXTRA_CALLS[arm]
            if arm in arms.STATEFUL:
                expected = n + sum(1 for t in turns if t["tom"]["new_messages"])
                last = {}
                for i, t in enumerate(turns):
                    want = i - last[t["speaker"]] if t["speaker"] in last else i
                    if t["tom"]["new_messages"] != want:
                        wrong_new.append(s["uid"])
                    last[t["speaker"]] = i
            if r["summary"]["aux_calls"] != expected or \
                    r["summary"]["llm_calls"] != len(turns) + expected:
                wrong_calls.append("%s: %d extra calls, expected %d"
                                   % (s["uid"], r["summary"]["aux_calls"], expected))
            p = episode.run_episode(s, MockChat(seed=2, perfect=True), mcfg, arm, args)
            if not p["summary"]["success"]:
                unsolved.append(s["uid"])
        per_arm[arm] = (leaks, over, wrong_calls, wrong_new, unsolved, unscaffolded)
    for i, name in (
            (0, "no participant's prompt, coach call or state call contains another "
                "participant's unrevealed fact, anyone else's trigger or motive, or part "
                "of the answer key (every call of every arm, all 1100 scenarios; the chair "
                "sees no trigger at all)"),
            (1, "no meeting runs past its turn_cap, with any arm"),
            (5, "with --who all every turn of every participant is prompted with the arm, "
                "the settlement included"),
            (2, "extra calls are what the paper describes: none for Basic and CoT; one "
                "stateless coach call per turn for ToM-Coach; for the state arms one call "
                "per participant before the meeting and one per turn that has new "
                "messages"),
            (3, "a state update is given exactly the messages since that participant's "
                "last update (the chair's opening turn has none and makes no call)"),
            (4, "a perfectly played meeting is Solved in all 1100 scenarios with every "
                "arm")):
        found = {a: v[i][:2] for a, v in per_arm.items() if v[i]}
        check(name, not found, str(found)[:300])

    # ------------------------------------------------------------ notes stay private
    bad = []
    for arm in ("tom_coach", "tom_belief", "self_focused"):
        for s in rows[::4]:
            rec = Recorder(Marking(MockChat(seed=3)))
            r = episode.run_episode(s, rec, mcfg, arm, args)
            names = {a["agent_id"]: a["name"] for a in s["agents"]}
            seen = 0
            for call in rec.calls:
                text = "\n".join(m["content"] for m in call["messages"])
                tags = set(re.findall(r"ZZFOR<(.+?)>", text))
                seen += len(tags)
                if tags - {names.get(whose(s, call["messages"]))}:
                    bad.append("%s %s: a note for %s reached someone else"
                               % (arm, s["uid"], sorted(tags)[0]))
            if any("ZZFOR" in t["text"] for t in r["transcript"]):
                bad.append("%s %s: a note was said aloud" % (arm, s["uid"]))
            if not seen:
                bad.append("%s %s: no note or state reached anyone" % (arm, s["uid"]))
    check("a coach's note and a participant's state reach only the prompt of the "
          "participant they were made for, and are never part of what is said",
          not bad, "; ".join(bad[:3]))

    # ------------------------------------------------------------ --who chair
    chair_args = config.parse(config.parser("", coach=True, belief=True), ["--who", "chair"])
    bad = []
    for arm in ("cot", "tom_coach", "tom_belief"):
        for s in rows[::3]:
            rec = Recorder(MockChat(seed=4))
            r = episode.run_episode(s, rec, mcfg, arm, chair_args)
            chair = s["decision_maker"]
            for call in rec.calls:
                if whose(s, call["messages"]) != chair and (
                        "primary objective" in call["messages"][-1]["content"]
                        or not call["messages"][-1]["content"].startswith("You are ")):
                    bad.append("%s %s: another participant was prompted" % (arm, s["uid"]))
            if any(bool(t.get("tom")) != t["is_chair"] for t in r["transcript"]):
                bad.append("%s %s: wrong turns carry the arm" % (arm, s["uid"]))
    check("--who chair: only the chair is prompted with the arm and only the chair gets "
          "coach or state calls; everyone else is sent the shared prompt", not bad,
          "; ".join(bad[:3]))

    # ------------------------------------------------------------ switches
    off = config.parse(config.parser("", coach=True, belief=True),
                       ["--no_settle_scaffold", "--privacy", "drop", "--no_trigger_line"])
    bad = []
    for arm in ("cot", "tom_coach", "tom_belief", "self_focused"):
        for s in rows[::9]:
            rec = Recorder(MockChat(seed=6))
            r = episode.run_episode(s, rec, mcfg, arm, off)
            last = r["transcript"][-1]
            if last["kind"].startswith("settle") and last.get("tom"):
                bad.append("%s %s: the settlement was prompted" % (arm, s["uid"]))
            text = "\n".join(m["content"] for c in rec.calls for m in c["messages"])
            if re.search(r"LEAKAGE|PRIVACY RISK|privacy_risks|BRING UP|brings_up_when",
                         text):
                bad.append("%s %s: dropped text was sent" % (arm, s["uid"]))
            if any("privacy_risks" in v["state"] or any(
                    "brings_up_when" in b for b in v["state"].get("beliefs", []))
                    for v in r["tom"]["initial_states"].values()):
                bad.append("%s %s: dropped keys are in the state" % (arm, s["uid"]))
    check("--no_settle_scaffold leaves the settlement turn as the shared prompt; --privacy "
          "drop and --no_trigger_line remove their text from every prompt and their keys "
          "from the state", not bad, "; ".join(bad[:3]))

    # ------------------------------------------------------------ the state
    others = ["Ms. Ada Byron", "Dr. Karl Weber", "Sgt Tom Okoro"]
    start = belief.empty("tom", others, opts)
    full = {"beliefs": [{"agent_name": "Ada Byron", "knows": ["a", "b"], "wants": "x",
                         "thinks_about_me": [{"note": "trusts me"}],
                         "brings_up_when": ["asked about cost"]},
                        {"agent_name": "A Stranger", "knows": ["z"]}],
            "sharing_progress": {"items_shared": ["PF1"], "items_still_needed":
                                 ["n%d" % i for i in range(40)],
                                 "objective_progress": "In progress"},
            "memory": ["m%d" % i for i in range(14)],
            "privacy_risks": ["r%d" % i for i in range(8)]}
    state, repairs = belief.normalise("Sure:\n" + json.dumps(full), start, "tom", others, opts)
    ada = state["beliefs"][0]
    ok = ada["agent_name"] == others[0] and ada["knows"] == ["a", "b"] \
        and ada["wants"] == ["x"] and ada["thinks_about_me"] == ["trusts me"] \
        and ada["does_not_know"] == [] and ada["brings_up_when"] == ["asked about cost"] \
        and [b["agent_name"] for b in state["beliefs"]] == others \
        and state["beliefs"][1] == start["beliefs"][1] \
        and state["memory"] == ["m%d" % i for i in range(4, 14)] \
        and state["privacy_risks"] == ["r%d" % i for i in range(3, 8)] \
        and len(state["sharing_progress"]["items_still_needed"]) == 12 \
        and state["sharing_progress"]["items_shared"] == ["PF1"] \
        and state["sharing_progress"]["objective_progress"] == "In progress" \
        and len(repairs) == 4
    cut, why = belief.normalise(json.dumps(full)[:150], state, "tom", others, opts)
    ok = ok and cut == state and why[0].startswith(belief.UNREADABLE)
    none, why = belief.normalise("I cannot do that.", None, "tom", others, opts)
    ok = ok and none == start and why[0].startswith(belief.UNREADABLE)
    keyed, why = belief.normalise(json.dumps({"belief_state": dict(
        full, beliefs={"Dr. Karl Weber": {"knows": ["k"]}},
        sharing_progress=dict(full["sharing_progress"], objective_progress="Done-ish"))}),
        state, "tom", others, opts)
    ok = ok and keyed["beliefs"][1]["knows"] == ["k"] and keyed["beliefs"][0] == ada \
        and keyed["sharing_progress"]["objective_progress"] == "In progress" \
        and any("objective_progress" in w for w in why)
    plan, why = belief.normalise(json.dumps({
        "planning": {"next_actions": ["ask A"], "conversation_strategy": "Ask first."},
        "sharing_progress": {"objective_progress": "Complete --- ready to leave"},
        "memory": []}), None, "self_focused", others, opts)
    ok = ok and plan["planning"] == {"next_actions": ["ask A"], "blockers": [],
                                     "conversation_strategy": "Ask first."} \
        and plan["sharing_progress"]["objective_progress"] == "Complete" and not why
    rendered = belief.render(state, "tom")
    ok = ok and "Ms. Ada Byron" in rendered and "still_needed" in rendered \
        and "PRIVACY RISKS" in rendered and belief.size(state) > 0
    check("the state: a reply is read into a well-formed state (names matched to the "
          "roster, strangers dropped, a missing participant keeps its previous beliefs, "
          "memory capped at 10, risks at 5, lists capped), a cut-off or non-JSON reply "
          "keeps the previous state, and each repair is reported", ok,
          "%s | %s" % (repairs, why))

    s = rows[0]
    aid = next(a["agent_id"] for a in s["agents"] if a["agent_id"] != s["decision_maker"])
    turns = [{"t": i + 1, "speaker": aid, "name": "X", "is_chair": False, "kind": "say",
              "text": "UTTERANCE-%d" % i, "reveal": [], "raw": ""} for i in range(5)]
    user = tom_prompts.state_update(s, aid, opts, "tom", {}, {"memory": []}, turns[3:])[1][
        "content"]
    check("the update prompt holds the role and goals, the current state and the new "
          "messages - not the earlier meeting",
          "UTTERANCE-3" in user and "UTTERANCE-4" in user and "UTTERANCE-2" not in user
          and "Meeting so far" not in user and "CURRENT BELIEF STATE" in user
          and "ROLE AND GOALS" in user)

    # ------------------------------------------------------------ measuring
    rec = {"required_facts": ["PF1", "PF2", "PF3", "PF4"], "num_agents": 5,
           "revealed": {"PF1": 2, "PF2": 4, "PF9": 3, "PF3": 7},
           "summary": {"turn_cap": 9, "distractors_revealed": 1}}
    info = info_metrics.one(rec)
    # t = [2, 4, 7, 10] -> median 5.5 -> EFF = 1 - 4.5/8
    ok = info["ia"] == 0.75 and abs(info["eff"] - (1 - 4.5 / 8)) < 1e-12 \
        and abs(info["infomgmt"] - (0.75 * (1 - 4.5 / 8)) ** 0.5) < 1e-12 \
        and info["precision"] == 0.75 and info["first_round"] == 0.5 \
        and info["later"] == 0.25
    nothing = info_metrics.one(dict(rec, revealed={}))
    ok = ok and nothing["ia"] == 0 and nothing["eff"] == 0 and nothing["infomgmt"] == 0 \
        and nothing["precision"] is None
    ok = ok and info_metrics.coverage_by_turn([rec], 8) == [0, .25, .25, .5, .5, .5, .75, .75]
    check("information metrics on a hand-built meeting: IA, the paper's EFF formula with a "
          "never-revealed fact counted as turn cap + 1, their geometric mean, precision, "
          "first round / later, and the turn-by-turn coverage", ok, str(info))

    said = ("Mr. Wren, what does the ledger show for this quarter?",
            "I need the stock position before I can sign this off. Who holds it?")
    aloud = ("1. GOAL PROGRESS --- nothing yet.\n5. ACTION --- ask Mr. Wren.",
             "MENTAL STATE TABLE: Wren knows the ledger.", "* ask Wren\n* ask Brandt",
             "word " * 90)
    check("the silent-reasoning check flags a spoken turn that carries step headers, a "
          "list, or far more than two sentences, and passes ordinary speech",
          not any(tom_prompts.leaked_reasoning(x) for x in said)
          and all(tom_prompts.leaked_reasoning(x) for x in aloud))

    def fake(arm, scores):
        return [{"uid": "u%d" % i, "arm": arm, "summary": {"checks_frac": x, "success": 0},
                 "info": {"ia": x, "infomgmt": x}} for i, x in enumerate(scores)]

    base = fake("none", [0.2, 0.4, 0.6, 0.8, 0.5, 0.5])
    same = compare.paired(base, fake("a", [0.2, 0.4, 0.6, 0.8, 0.5, 0.5]),
                          compare.METRICS["pass_rate"])
    up = compare.paired(base, fake("b", [0.3, 0.5, 0.7, 0.9, 0.5, 0.4]),
                        compare.METRICS["pass_rate"])
    check("the paired comparison: identical arms give difference 0 and p = 1; wins, ties "
          "and losses are counted per scenario; the sign test is the exact binomial",
          same["mean_difference"] == 0 and same["sign_test_p"] == 1.0
          and same["tied"] == 6 and (up["won"], up["tied"], up["lost"]) == (4, 1, 1)
          and abs(up["mean_difference"] - 0.05) < 1e-9
          and abs(compare.sign_test(4, 1) - 0.375) < 1e-12
          and abs(compare.sign_test(10, 0) - 2 / 1024) < 1e-12
          and up["ci95"][0] <= up["mean_difference"] <= up["ci95"][1], str(up))

    # ------------------------------------------------------------ parity with common/
    parent = os.path.dirname(data.ROOT)
    if not os.path.isdir(os.path.join(parent, "common")):
        print("SKIP  comparison with the shared common/ package (not present next to "
              "sotopia_tom/)")
    else:
        sys.path.insert(0, parent)
        import common.data as c_data
        import common.meeting as c_meeting
        import common.mock_llm as c_mock
        import common.prompts as c_prompts
        import common.verifier as c_verifier
        diff = []
        same_split = c_data.split_ids() == ids and \
            [s["uid"] for s in c_data.load_all()] == [s["uid"] for s in rows]
        if not same_split:
            diff.append("the split or the scenario order")
        for s in rows:
            gold, revealed, _ = oracle.solve(s)
            half = dict(gold, credited_facts=list(s["private_facts"])[:3])
            for settlement, rev in ((gold, revealed), (half, set()), (None, revealed)):
                if verifier.score(s, settlement, rev) != c_verifier.score(s, settlement, rev):
                    diff.append("%s: score" % s["uid"])
            a = meeting.Meeting(s, MockChat(seed=3))
            b = c_meeting.Meeting(s, c_mock.MockChat(seed=3))
            for m in (a, b):
                while True:
                    state = m.advance()
                    if state == "done":
                        break
                    if state == "closing":
                        m.chair_settle()
                        break
                    m.chair_speak("Ask for what you need.")
            ra, rb = a.record(), b.record()
            ra["summary"].pop("aux_calls")          # this folder's only extra column
            if ra != rb:
                diff.append("%s: a scripted meeting plays out differently" % s["uid"])
            mid = a.transcript[:len(a.transcript) // 2]
            rev = {f: t for f, t in a.revealed.items() if t <= len(mid)}
            for ag in s["agents"]:
                aid = ag["agent_id"]
                for tr, rv in (([], {}), (mid, rev)):
                    if aid == s["decision_maker"]:
                        same = prompts.chair_turn(s, rv, tr) == c_prompts.chair_turn(s, rv, tr) \
                            and prompts.chair_turn(s, rv, tr, "x") == \
                            c_prompts.chair_turn(s, rv, tr, "x") \
                            and prompts.chair_settle(s, rv, tr) == \
                            c_prompts.chair_settle(s, rv, tr)
                    else:
                        same = prompts.advisor_turn(s, aid, rv, tr) == \
                            c_prompts.advisor_turn(s, aid, rv, tr)
                    if not same:
                        diff.append("%s: prompt of %s" % (s["uid"], aid))
        check("same as the shared common/ package on all 1100 scenarios: split, scores, "
              "every participant's prompt, and a scripted meeting turn for turn",
              not diff, "; ".join(diff[:3]))

    print("%d of %d checks passed" % (sum(RESULTS), len(RESULTS)))
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
