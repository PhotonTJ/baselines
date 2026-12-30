"""Checks the data, the meeting rules and everything SOTOPIA-Omega adds, with a scripted
model.

    python selftest.py

A few minutes, no GPU, no model download, no network. Run it once after copying the folder
and after any change to the code. It must end with "N of N checks passed".

What it cannot check: the PyTorch code of step 2 (student.py). `python smoke_test.py` on
the training machine does that.

The last check compares this folder with the shared `common/` package the other baselines
use (split, scores, every participant's prompt, a scripted meeting turn for turn). It is
skipped, with a note, when `common/` is not next to this folder.
"""
import collections
import copy
import hashlib
import json
import os
import shutil
import sys
import tempfile

import compare
import config
import corpus
import data
import evaluate
import generate
import info_metrics
import meeting
import omega_prompts
import oracle
import paper
import prompts
import rating
import runlog
import sdiv
import step1_generate
import strategy
import student
import training
import verifier
from mock_llm import MockChat

RESULTS = []
LIVE = {}                       # the meeting being played, for the Recorder

PAPER_FILES = {
    "generator_prompts.py": "34c23c2057d644fbed6e690a081e7a3f74664cde9df93cbd7b7ffaa85a5d719b",
    "neg_0_change_style.py": "983a942e916d1986464efce0dc030c56cc2d907bd8bc78692d688a0851d935a9",
    "neg_1_1_init_utility.py": "9795032ffb5446d940f77d122abe4350e627d4990005ab797aa85bf6cf5c5d23",
    "neg_1_2_resource_assessment_have_case.py": "ee1690c8db731008aed0038cce480f910ec83e74f2748d9ddc251d0138e2e922",
    "neg_2_1_guess_other_utility.py": "d4d2122b3caf32bf3b0c3ad8e1566d21b9c3032133b8bd85e17feba121314a08",
    "neg_2_2_assessment_difference_have_case.py": "8fe2649413d284e70d185db456655a7456a77844c1a2c3e807cde75ab12e078a",
    "neg_3_1_proposed_draft.py": "cba191d0068b9963454540ceae774d029b2066639e8e16585f4daee8e5a7b79f",
    "neg_3_2_update_utility_together.py": "c4e3d359480fd1b58aa0ef63ddb722d91799e59aae222f6ce4d683b6f70d03c1",
    "neg_3_3_give_proposed.py": "3ea0a44c532714b9b3bd42fe1a5808588ad6958ca6616aa3edc26278f6cf0f83",
    "neg_3_4_confirm_proposal.py": "7c78e701713ef2270e693813900d1683ec06403e11fd7bd99b0676cb3e54e333",
    "prompt_step_score.py": "7286884d52306dd8879318122b0fa4235f656ec9f9e15de5aef8e0097ade21ed",
}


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

    def __init__(self, inner, name="recorder"):
        self.inner, self.calls, self.name = inner, [], name

    def chat(self, messages, **kw):
        out = self.inner.chat(messages, **kw)
        self.calls.append({"messages": messages, "replies": out, "model": self.name,
                           "revealed": set(LIVE["m"].revealed), "kw": kw})
        return out


def kind_of(call):
    system = call["messages"][0]["content"]
    if system == omega_prompts.RATING_SYSTEM:
        return "rating"
    if system == omega_prompts.NSI_SYSTEM:
        return "thinking"
    return "utterance"


def whose(s, call):
    """The participant a call was made for (agent id); None for a rating."""
    user = call["messages"][-1]["content"]
    for a in s["agents"]:
        if user.startswith("You are %s, %s." % (a["name"], a["role"])):
            return a["agent_id"]
    return None


def hidden_material(s, agent_id, revealed, text):
    """Anything in `text` that `agent_id` must not have seen (None: a non-participant,
    who may see only what is public)."""
    out = []
    visible = {fact["text"] for fid, fact in s["private_facts"].items()
               if fact["owner"] == agent_id or fid in revealed}
    chair = agent_id == s["decision_maker"]
    for fid, fact in s["private_facts"].items():
        mine = agent_id is not None and fact["owner"] == agent_id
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


def with_args(**changes):
    args = config.defaults()
    for k, v in changes.items():
        setattr(args, k, v)
    return args


def core(record):
    """A record without what generate.play adds to it."""
    return {k: v for k, v in record.items()
            if k not in ("mode", "required_facts", "info", "omega")}


def main():
    rows = data.load_all()
    ids = data.split_ids()
    by_uid = {s["uid"]: s for s in rows}
    train = data.load("train")
    args = config.defaults()
    mcfg = config.meeting_config(args)
    wide = dict(rate_from="opening", inject_settlement=True)    # every action eligible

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

    # ------------------------------------------------------------ defaults
    want = dict(who="all", expert_llm="Qwen/Qwen3.5-9B", signal="exact",
                rate_from="round1", nsi_calls=1, inject_settlement=False, filter="rating",
                keep="passing", corpus_actions="spoken", lora_r=16, lora_alpha=32,
                lora_dropout=0.05, lr=1e-4, val_split="random", val_size=0.1,
                checkpoint="best_loss", expert_temperature=1.0, expert_top_p=0.95,
                student_temperature=0.0, sdiv="auto", seed=1, max_attempts=4,
                goal_c=7.5, goal_c_high=8.5, goal_p=8.5, rating_samples=3,
                accept_with_nsi=8.0, accept_without_nsi=8.5, epochs=3, batch_size=32,
                cutoff_len=4096, llm="Qwen/Qwen3-8B")
    wrong = {k: getattr(args, k) for k, v in want.items() if getattr(args, k) != v}
    check("the defaults are the chosen ones: the plan's alternative column for O1-O14 and "
          "one seed (O15); the paper's thresholds, bars, attempts, epochs and batch size",
          not wrong, str(wrong))

    # ------------------------------------------------------------ the authors' texts
    changed = []
    for name, digest in PAPER_FILES.items():
        with open(os.path.join(paper.FOLDER, name), "rb") as f:
            got = hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()
        if got != digest:
            changed.append(name)
    check("the 11 files of the authors' prompts in paper_prompts/ are unchanged",
          not changed and len(PAPER_FILES) == 11, str(changed))

    sources = {"rating": paper.STEP_SCORE, "ssi": paper.SSI_SENTENCE,
               "style": paper.STYLE_SENTENCE}
    built = {"rating": omega_prompts.RATING, "ssi": omega_prompts.SSI,
             "style": omega_prompts.STYLE}
    bad = []
    for name, text in sources.items():
        for tag, old, new in omega_prompts.EDITS[name]:
            if text.count(old) != 1:
                bad.append("%s/%s applies %d times" % (name, tag, text.count(old)))
            text = text.replace(old, new)
        if text != built[name]:
            bad.append("%s is not the paper's text plus its edits" % name)
    leftovers = [w for w in ("agent1_name", "agent2_name", "social goal", "step3", "step5",
                             "said their goodbyes", "both parties")
                 if w in omega_prompts.RATING]
    leftovers += [w for w in ("argument", "other party", "both sides")
                  if w in omega_prompts.SSI]
    check("the rating prompt, the SSI sentence and the style sentence are the authors' "
          "text plus %d listed edits, each applying exactly once; nothing about two "
          "parties, leaving or the stop flag is left" % len(omega_prompts.edits()),
          not bad and not leftovers, "; ".join(bad + leftovers))

    # ------------------------------------------------------------ the threshold function
    def paper_rule(c, p):
        if c <= 7.5 and p < 8.5:
            return "nsi"
        if (c <= 7.5 and p >= 8.5) or (7.5 < c < 8.5 and p < 8.5):
            return "ssi"
        return "nsc"

    grid = [x / 4 for x in range(0, 41)]
    mismatch = [(c, p) for c in grid for p in grid if rating.choose(c, p) != paper_rule(c, p)]
    edge = {(7.5, 8.4): "nsi", (7.5, 8.5): "ssi", (0, 0): "nsi", (0, 10): "ssi",
            (8.0, 8.0): "ssi", (8.0, 8.5): "nsc", (8.5, 8.0): "nsc", (10, 10): "nsc"}
    check("the threshold function is the paper's Eq. 3 on a grid of 1681 ratings and at "
          "its 8 boundary cases",
          not mismatch and all(rating.choose(*k) == v for k, v in edge.items()),
          str(mismatch[:3]))

    # ------------------------------------------------------------ the exact signal
    s0 = next(s for s in train if len(meeting.required_reveals(s)) >= 4
              and s["interaction_config"]["turn_cap"] >= s["num_agents"] + 4)
    m = meeting.Meeting(s0, MockChat(seed=1, perfect=True), mcfg)
    opening = rating.exact(m)
    needed = sorted(meeting.required_reveals(s0))
    n = s0["num_agents"]
    for t in range(1, n + 1):                      # the chair and each other once
        m._append(m._speaker(t), "say", "x", "x")
    m.revealed = {needed[0]: 2, needed[1]: 3}
    after = rating.exact(m)
    done, total = rating.advisor_turns(m)
    share = 2 / len(needed)
    check("the exact signal: at the opening goal_c = goal_p = 0; after one round goal_c = "
          "10 x the share of the needed facts on the record and goal_p projects that "
          "share over the turns the others still have",
          opening["goal_c"] == 0 and opening["goal_p"] == 0
          and done == n - 1 and total == s0["interaction_config"]["turn_cap"] - 3
          and abs(after["goal_c"] - 10 * share) < 1e-3
          and abs(after["goal_p"] - 10 * min(1, share * total / done)) < 1e-3,
          "%s %s" % (opening, after))

    # ------------------------------------------------------------ reading a rating
    whole = '{"step1": {"analysis": "a", "score": 6}, "step2": {"analysis": "b", "score": "8"}}'
    cut = '{"step1": {"analysis": "a", "score": "7"}, "step2": {"analysis": "b", "score": 9'

    class Fixed:
        def __init__(self, replies):
            self.replies = replies

        def chat(self, messages, n=1, **kw):
            return list(self.replies)[:n]

    m = meeting.Meeting(s0, None, mcfg)
    mixed = rating.rate(m, Fixed([whole, "no idea", cut]), samples=3)
    none = rating.rate(m, Fixed(["no", "", "{}"]), samples=3)
    check("a rating reply is read whole, with scores as strings, and when cut off; "
          "unreadable replies are dropped from the average and reported; nothing readable "
          "scores 0 and is flagged",
          rating.parse(whole) == (6.0, 8.0) and rating.parse(cut) == (7.0, 9.0)
          and rating.parse("fine") is None and rating.parse('{"step1": {"score": 11}}') is None
          and mixed["goal_c"] == 6.5 and mixed["goal_p"] == 8.5 and mixed["readable"] == 2
          and none["unreadable"] and none["goal_c"] == 0 and len(m.problems) == 2
          and m.aux_calls == 2, "%s %s" % (mixed["goal_c"], none))

    # ------------------------------------------------------------ where injection can happen
    counts = [strategy.eligible_actions(s, args) for s in train]
    some = sum(1 for e, _ in counts if e)
    chair_only = [strategy.eligible_actions(s, with_args(who="chair"))[0] for s in train]
    everything = [strategy.eligible_actions(s, with_args(**wide)) for s in train]
    played = []
    for s in train[:150]:
        llm = Recorder(MockChat(seed=5))
        r = generate.play(s, llm, mcfg, with_args(), "nsi", judge=False)
        e, actions = strategy.eligible_actions(s, args)
        marked = [t for t in r["transcript"] if t["omega"]["eligible"]]
        ok = len(marked) == e == r["omega"]["eligible_actions"] \
            and len(r["transcript"]) == actions \
            and all(t["t"] > s["num_agents"] and t["kind"] == "say" for t in marked) \
            and sum(kind_of(c) == "thinking" for c in llm.calls) == e
        if not ok:
            played.append(s["uid"])
    check("with the chosen settings an action can be injected only after every "
          "participant has had a turn, and never the settlement: 418 of the 720 train "
          "scenarios have such an action (973 in all, 418 of them the chair's); "
          "--rate_from opening --inject_settlement makes every action eligible; the "
          "count worked out from the turn order matches 150 played meetings",
          some == 418 and sum(e for e, _ in counts) == 973 and sum(chair_only) == 418
          and all(e == a for e, a in everything) and not played,
          "%d scenarios, %d actions, chair %d, %s" % (
              some, sum(e for e, _ in counts), sum(chair_only), played[:3]))

    # ------------------------------------------------------------ raw = the plain meeting
    diff = []
    for s in rows:
        a = plain_meeting(s, MockChat(seed=3), mcfg)
        b = generate.play(s, MockChat(seed=3), mcfg, args, "raw")
        if a != core(b) or b["summary"]["aux_calls"] != 0:
            diff.append(s["uid"])
    check("--corpus raw is the plain meeting of every other baseline, turn for turn, on "
          "all 1100 scenarios, with no extra call", not diff, str(diff[:3]))

    diff = []
    for s in train:
        if strategy.eligible_actions(s, args)[0]:
            continue
        a = generate.play(s, MockChat(seed=3), mcfg, args, "raw")
        for mode in ("dsi", "nsi", "ssi"):
            b = generate.play(s, MockChat(seed=3), mcfg, args, mode)
            if [(t["text"], t["reveal"]) for t in a["transcript"]] != \
                    [(t["text"], t["reveal"]) for t in b["transcript"]] \
                    or b["summary"]["aux_calls"] or b["omega"]["eligible_actions"]:
                diff.append("%s/%s" % (s["uid"], mode))
    check("in the 302 train scenarios with no eligible action a dsi, nsi or ssi meeting "
          "is played exactly like a raw one, with no extra call", not diff, str(diff[:3]))

    # ------------------------------------------------------------ hidden material, and what is added
    leaks, not_added, misplaced, n_calls = [], [], [], collections.Counter()
    for i, s in enumerate(rows):
        for mode, extra in (("dsi", dict(signal="rating")), ("nsi", dict(nsi_calls=3)),
                            ("ssi", {})):
            if (i + ("dsi", "nsi", "ssi").index(mode)) % 3:
                continue                            # each scenario in one mode: ~370 each
            a = with_args(**dict(wide, **extra))
            llm = Recorder(MockChat(seed=7))
            r = generate.play(s, llm, mcfg, a, mode, judge=True)
            for c in llm.calls:
                kind = kind_of(c)
                n_calls[kind] += 1
                agent = whose(s, c)
                text = "\n".join(x["content"] for x in c["messages"])
                found = hidden_material(s, agent, c["revealed"], text)
                if found or (kind == "rating") != (agent is None):
                    leaks.append("%s %s: %s" % (s["uid"], kind, found))
            # every utterance prompt is the shared prompt, or the shared prompt plus the
            # instruction of exactly that turn
            sent = [c for c in llm.calls if kind_of(c) == "utterance"]
            ex = corpus.examples(s, r, "all", "all")
            turns = {t["t"]: t for t in r["transcript"]}
            for c, e in zip(sent, [e for e in ex]):
                got, plain = c["messages"][1]["content"], e["messages"][1]["content"]
                strat = turns[e["t"]]["omega"]["strategy"]
                marks = [mk for mk in omega_prompts.LEAK_MARKS if mk in got]
                if strat == "nsc":
                    if got != plain or marks:
                        not_added.append("%s t%d plain turn differs" % (s["uid"], e["t"]))
                else:
                    is_chair = e["role"] == "chair"
                    if strat == "ssi":
                        ins = omega_prompts.ssi(is_chair)
                    else:
                        draft = turns[e["t"]]["omega"]["thinking"][-1]["read"]["step3"]
                        ins = omega_prompts.nsi_instruction(draft, is_chair)
                    if e["kind"] == "say" and not is_chair:
                        removed = got.replace(ins + "\n", "", 1)
                    else:
                        removed = got.replace(" " + ins, "", 1)
                    if removed != plain or not marks:
                        not_added.append("%s t%d %s" % (s["uid"], e["t"], strat))
                    if whose(s, c) != e["agent"]:
                        misplaced.append("%s t%d" % (s["uid"], e["t"]))
            if len(sent) != len([t for t in r["transcript"]]):
                not_added.append("%s: %d utterance calls, %d turns"
                                 % (s["uid"], len(sent), len(r["transcript"])))
    check("no call of any mode - utterance, rating or hidden thinking - shows anyone a "
          "fact that is not theirs and not on the record, a trigger or motive they should "
          "not see, or any part of the answer key; a rating sees only what is public "
          "(all 1100 scenarios, every action eligible; %d utterances, %d ratings, %d "
          "thinking calls)" % (n_calls["utterance"], n_calls["rating"], n_calls["thinking"]),
          not leaks and min(n_calls.values()) > 300, str(leaks[:3]))
    check("a strategy only ADDS one instruction to the shared prompt of the participant "
          "it was chosen for: taking it out gives back the shared prompt, word for word, "
          "and a plain turn is the shared prompt", not not_added and not misplaced,
          str((not_added + misplaced)[:3]))

    # ------------------------------------------------------------ NSI does not revert
    bad = []
    seen_switch = 0
    for s in train[:200]:
        a = with_args(signal="rating", **wide)
        llm = Recorder(MockChat(seed=11))
        r = generate.play(s, llm, mcfg, a, "dsi")
        marked = [t["omega"] for t in r["transcript"] if t["omega"]["eligible"]]
        first = next((i for i, o in enumerate(marked) if o["strategy"] == "nsi"
                      or o.get("nsi_failed")), None)
        if first is not None:
            seen_switch += 1
            later = marked[first + 1:]
            if any("rating" in o or not (o["strategy"] == "nsi" or o.get("nsi_failed"))
                   or not o.get("carried_over") for o in later):
                bad.append(s["uid"])
            ratings = sum(kind_of(c) == "rating" for c in llm.calls)
            if ratings != first + 1:
                bad.append("%s: %d ratings" % (s["uid"], ratings))
        elif sum(kind_of(c) == "rating" for c in llm.calls) != len(marked):
            bad.append("%s: not every decision rated" % s["uid"])
    check("dynamic injection: every eligible action is rated until NSI is chosen; from "
          "then on every eligible action of the meeting is NSI and nothing is rated again "
          "(%d of 200 meetings switched)" % seen_switch, not bad and seen_switch > 20,
          str(bad[:3]))

    # ------------------------------------------------------------ the hidden reply
    read = strategy.read_steps
    check("a hidden thinking reply is read whole, inside or outside a \"thought\" object, "
          "and step by step when it was cut off; a missing draft means the turn is played "
          "plain and counted",
          read('{"thought": {"step1": "a", "step2": "b", "step3": "c"}}', (1, 2, 3))
          == {1: "a", 2: "b", 3: "c"}
          and read('{"step3": "ask Ana"}', (3,)) == {3: "ask Ana"}
          and read('{"thought": {"step1": "a", "step2": "b", "step3": "ask An', (1, 2, 3))
          == {1: "a", 2: "b", 3: "ask An"}
          and read("let me think", (1, 2, 3)) == {}
          and omega_prompts.nsi_instruction('say "x"', True).count('"') == 2)

    # ------------------------------------------------------------ the corpus
    bad, n_ex = [], 0
    for s in train[:300]:
        llm = Recorder(MockChat(seed=13))
        r = generate.play(s, llm, mcfg, args, "raw")
        sent = [c for c in llm.calls]
        ex = corpus.examples(s, r, "all", "all")
        usable = [t for t in r["transcript"]
                  if t["text"].strip() and t["kind"] in ("say", "settle")]
        if len(ex) != len(usable):
            bad.append("%s: %d examples for %d usable turns" % (s["uid"], len(ex),
                                                                 len(usable)))
        for e in ex:
            n_ex += 1
            c = sent[e["t"] - 1]
            t = r["transcript"][e["t"] - 1]
            if e["messages"] != c["messages"]:
                bad.append("%s t%d: not the prompt that was sent" % (s["uid"], e["t"]))
            if e["role"] == "chair":
                right = e["target"] == t["text"]
            else:
                obj = json.loads(e["target"])
                right = obj == {"say": t["text"], "reveal": t["reveal"]} and all(
                    s["private_facts"][f]["owner"] == e["agent"] for f in obj["reveal"])
            if not right or corpus.leaks(e):
                bad.append("%s t%d: target" % (s["uid"], e["t"]))
        spoken = corpus.examples(s, r, "all", "spoken")
        chair = corpus.examples(s, r, "chair", "all")
        if any(e["kind"] != "say" for e in spoken) or any(e["role"] != "chair" for e in chair) \
                or len(spoken) != sum(1 for t in usable if t["kind"] == "say"):
            bad.append("%s: selection" % s["uid"])
    check("every training example's input is exactly the prompt a plain meeting sends at "
          "that turn, and its output is the action as the meeting took it (a "
          "participant's reply re-serialised with only the reveals that were accepted); "
          "--corpus_actions spoken leaves the settlement out, --who chair keeps the "
          "chair's turns only (%d examples, 300 scenarios)" % n_ex, not bad and n_ex > 2000,
          str(bad[:3]))

    bad = []
    for s in train[:200]:
        r = generate.play(s, MockChat(seed=17), mcfg, with_args(**wide), "nsi")
        for e in corpus.examples(s, r, "all", "all"):
            if corpus.leaks(e):
                bad.append("%s t%d" % (s["uid"], e["t"]))
        if not any(e["strategy"] == "nsi" for e in corpus.examples(s, r, "all", "all")):
            bad.append("%s: no injected action" % s["uid"])
    poisoned = corpus.examples(train[0], generate.play(train[0], MockChat(seed=1), mcfg,
                                                       args, "raw"))[:1]
    poisoned[0]["messages"][1]["content"] += " " + omega_prompts.ssi(True)
    try:
        corpus.check(poisoned)
        refused = False
    except SystemExit:
        refused = True
    check("examples made from injected actions carry no strategy text (200 meetings in "
          "which every action was injected), and a corpus that does is refused",
          not bad and refused, str(bad[:3]))

    items = [dict(uid="u%d" % (i // 7), attempt=1, t=i % 7, messages=[], target="x")
             for i in range(700)]
    tr, va = corpus.split_random(items, 0.1, 1)
    tr2, va2 = corpus.split_random(items, 0.1, 1)
    ts, vs = corpus.split_by_scenario(items, 0.1, 1)
    check("the held-out split: a random 10% of the examples (the released script), the "
          "same for the same seed, different for another; --val_split scenario leaves no "
          "scenario on both sides",
          len(va) == 70 and len(tr) == 630 and va == va2
          and va != corpus.split_random(items, 0.1, 2)[1]
          and {e["uid"] for e in tr} & {e["uid"] for e in va}
          and not {e["uid"] for e in ts} & {e["uid"] for e in vs} and len(vs) == 70)

    # ------------------------------------------------------------ the regeneration loop
    real_play = generate.play

    def scripted(scores, nsi_used=False, solved=()):
        state = {"k": 0}

        def fake(scenario, llm, mcfg_, args_, mode, side_llm=None, voices=None, judge=False):
            k = state["k"]
            state["k"] += 1
            return {"uid": scenario["uid"], "transcript": [],
                    "summary": {"success": int(k in solved), "checks_frac": scores[k] / 10},
                    "omega": {"nsi_used": nsi_used,
                              "final_rating": {"goal_c": scores[k], "unreadable": False}}}
        return fake

    def loop(scores, **kw):
        nsi_used = kw.pop("nsi_used", False)
        solved = kw.pop("solved", ())
        generate.play = scripted(scores, nsi_used, solved)
        try:
            out = generate.attempts(train[0], None, mcfg, with_args(**kw), "dsi")
        finally:
            generate.play = real_play
        return [(r["attempt"], r["omega"]["passed"], r["omega"]["kept"]) for r in out], out

    a, _ = loop([5, 9, 7, 9])
    b, _ = loop([5, 9, 7, 9], keep="best")
    c, raw_c = loop([5, 7, 7, 6])
    d, _ = loop([8.2, 8.2, 8.2, 8.2], nsi_used=True)
    e, _ = loop([8.2, 8.2, 8.2, 8.2])
    f, _ = loop([9, 9, 3, 3], filter="verifier", solved=(2,))
    check("the regeneration loop: --keep passing plays all 4 attempts and keeps every one "
          "that passes; --keep best stops at the first that passes; when none passes the "
          "best is kept, the earlier one on a tie; the bar is 8.0 when NSI was used and "
          "8.5 when it was not; --filter verifier passes only a solved meeting",
          a == [(1, False, False), (2, True, True), (3, False, False), (4, True, True)]
          and b == [(1, False, False), (2, True, True)]
          and c == [(1, False, False), (2, False, True), (3, False, False), (4, False, False)]
          and raw_c[1]["omega"]["kept_because"] == "best of 4, none passed"
          and raw_c[-1]["last_attempt"] and all(x[1] for x in d) and not any(x[1] for x in e)
          and [x[1] for x in f] == [False, False, True, False],
          "%s %s %s" % (a, b, c))

    # ------------------------------------------------------------ call estimate
    low, high = step1_generate.estimate(train[:60], args, "raw")
    used = 0
    for s in train[:60]:
        used += sum(r["summary"]["llm_calls"] for r in generate.attempts(
            s, MockChat(seed=19), mcfg, args, "raw"))
    lo2, hi2 = step1_generate.estimate(train[:60], with_args(signal="rating"), "dsi")
    used2 = 0
    for s in train[:60]:
        used2 += sum(r["summary"]["llm_calls"] for r in generate.attempts(
            s, MockChat(seed=19), mcfg, with_args(signal="rating"), "dsi"))
    check("--dry_run's estimate: exact for a raw corpus, and a dsi run stays inside the "
          "stated range", low == high == used and lo2 <= used2 <= hi2,
          "raw %d..%d used %d; dsi %d..%d used %d" % (low, high, used, lo2, hi2, used2))

    # ------------------------------------------------------------ perfect play
    unsolved = []
    variants = [("raw", {}), ("dsi", {}), ("dsi", dict(signal="rating", **wide)),
                ("nsi", dict(nsi_calls=3, **wide)), ("ssi", dict(who="chair", **wide))]
    for s in rows:
        for mode, extra in variants:
            r = generate.play(s, MockChat(perfect=True), mcfg, with_args(**extra), mode)
            if not r["summary"]["success"]:
                unsolved.append("%s/%s" % (s["uid"], mode))
    check("a meeting played perfectly is solved in every mode and with every switch, on "
          "all 1100 scenarios (injection never makes a meeting unsolvable)",
          not unsolved, str(unsolved[:3]))

    # ------------------------------------------------------------ how the student plays
    bad = []
    for who in ("all", "chair"):
        for s in data.load("valid"):
            stu, base = Recorder(MockChat(seed=23), "student"), Recorder(MockChat(seed=23),
                                                                         "base")
            r = generate.play(s, base, mcfg, args, "raw",
                              voices=evaluate.voices(s, args, who, stu))
            for c in stu.calls + base.calls:
                agent = whose(s, c)
                trained = who == "all" or agent == s["decision_maker"]
                right_model = (c["model"] == "student") == trained
                right_temp = c["kw"]["temperature"] == (0.0 if trained else 0.8)
                marks = [mk for mk in omega_prompts.LEAK_MARKS
                         if mk in c["messages"][1]["content"]]
                if not (right_model and right_temp) or marks or kind_of(c) != "utterance":
                    bad.append("%s %s %s" % (who, s["uid"], agent))
            if r["summary"]["aux_calls"] or len(stu.calls) + len(base.calls) != \
                    len(r["transcript"]):
                bad.append("%s %s: calls" % (who, s["uid"]))
    sampled = evaluate.voices(rows[0], with_args(student_temperature=-1), "all", None)
    check("at test time the student gets the shared prompts and nothing else - no "
          "rating, no strategy, no hidden call; --who all: it speaks for every "
          "participant, greedy; --who chair: for the chair only, the others are the base "
          "model sampled at 0.8; --student_temperature -1 samples it like the meeting",
          not bad and all(v["temperature"] is None for v in sampled.values()), str(bad[:3]))

    # ------------------------------------------------------------ the training loop
    tmp = tempfile.mkdtemp()
    try:
        a = with_args(llm="mock", epochs=3, batch_size=16, checkpoint="final")
        run = runlog.Run(tmp, config.STEP2, "t", config.as_dict(a))
        ex = [dict(uid="u%d" % i, attempt=1, t=1,
                   messages=[{"role": "user", "content": "q"}], target="a")
              for i in range(100)]
        tr, va = corpus.split_random(ex, 0.1, 1)
        learner = student.fresh(a)
        out = training.train(run, a, learner, tr, va, {"who": "all", "corpus": "dsi"})
        metas = {n: student.read_meta(run.path(os.path.join("checkpoints", n)))
                 for n in ("epoch1", "epoch2", "epoch3", "best", "final")}
        chosen = student.read_meta(run.path("student"))
        ok = out["total_steps"] == 18 and out["steps_per_epoch"] == 6 \
            and out["warmup_steps"] == 1 and len(out["log"]) == 18 \
            and [e["when"] for e in out["evals"]] == [
                "before training", "end of epoch 1", "end of epoch 2", "end of epoch 3"] \
            and out["final"] == "epoch3" and out["chosen"] == "epoch3" \
            and metas["final"]["epoch"] == 3 and metas["best"]["epoch"] == \
            int(out["best"][-1]) and chosen["epoch"] == 3 and chosen["who"] == "all" \
            and out["best"] == min(out["checkpoints"], key=lambda c: c["val_loss"])["name"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    check("the training loop: 90 examples at batch 16 are 6 steps an epoch, the warm-up is "
          "3% of the steps, the held-out loss is measured before training and after "
          "every epoch, an adapter is saved per epoch, `best` is the lowest held-out "
          "loss, `final` the last epoch, and student/ is the one --checkpoint asks for",
          ok, str({k: out[k] for k in ("total_steps", "steps_per_epoch", "warmup_steps",
                                       "best", "final", "chosen")}))

    # ------------------------------------------------------------ S_div and the other metrics
    bow = sdiv.BagOfWords()
    same = sdiv.s_div(["ask for the figures"] * 4, bow)
    apart = sdiv.s_div(["alpha beta", "gamma delta", "epsilon zeta"], bow)
    half = sdiv.s_div(["a b", "a c"], bow, alpha=2)        # sim 0.5 -> (1 - 0.25) ** 2
    rec = {"transcript": [
        {"kind": "say", "speaker": "A1", "text": "one two"},
        {"kind": "say", "speaker": "A2", "text": "three four"},
        {"kind": "say", "speaker": "A1", "text": "one two"},
        {"kind": "settle", "speaker": "A1", "text": "one two"}]}
    got = sdiv.one(rec, bow)
    check("S_div: the same thing said four times scores 0, three unrelated actions score "
          "1, a hand-computed pair matches, fewer than two actions give no score, and a "
          "meeting gets one score over all spoken turns and one over each participant's "
          "own (the settlement is not an action)",
          same == 0 and apart == 1 and abs(half - 0.5625) < 1e-9
          and sdiv.s_div(["only one"], bow) is None and sdiv.s_div(["a", "b"], None) is None
          and got["participant"] < 1e-9 and got["participants_scored"] == 1
          and 0 < got["meeting"] < 1, "%s %s %s %s" % (same, apart, half, got))

    s = rows[0]
    needed = sorted(meeting.required_reveals(s))
    cap = s["interaction_config"]["turn_cap"]
    fake = {"required_facts": needed, "revealed": {needed[0]: 2}, "num_agents": s["num_agents"],
            "summary": {"turn_cap": cap, "distractors_revealed": 0}}
    one = info_metrics.one(fake)
    base_r = [dict(uid=str(i), summary={"checks_frac": 0.5, "success": 0},
                   info={"ia": 0.5, "infomgmt": 0.5}) for i in range(10)]
    better = copy.deepcopy(base_r)
    for r in better[:6]:
        r["summary"]["checks_frac"] = 0.75
    p = compare.paired(base_r, better, compare.METRICS["pass_rate"])
    z = compare.paired(base_r, base_r, compare.METRICS["pass_rate"])
    check("information metrics and the paired comparison: one of the needed facts on the "
          "record gives IA = 1 / needed; identical rows differ by 0 with p = 1; six wins "
          "in ten give +0.15 and the sign test's p",
          abs(one["ia"] - 1 / len(needed)) < 1e-9 and one["first_round"] == one["ia"]
          and z["mean_difference"] == 0 and z["sign_test_p"] == 1.0
          and p["mean_difference"] == 0.15 and p["won"] == 6 and p["tied"] == 4
          and p["sign_test_p"] == 0.0312, "%s %s" % (one, p))

    # ------------------------------------------------------------ where a key may go
    import llm as llm_mod
    saved = {k: os.environ.get(k) for k in ("EXPERT_API_BASE", "EXPERT_API_KEY",
                                            "OPENAI_API_KEY", "OPENROUTER_API_KEY",
                                            "LLM_API_BASE", "LLM_API_KEY")}
    real_env_file = llm_mod.read_env_file
    llm_mod.read_env_file = lambda path=None: None
    try:
        for k in saved:
            os.environ.pop(k, None)
        os.environ["OPENAI_API_KEY"] = "test-openai"
        os.environ["OPENROUTER_API_KEY"] = "test-openrouter"
        default = llm_mod.APIChat("m", "EXPERT")
        os.environ["EXPERT_API_KEY"] = "test-openai"
        try:
            llm_mod.APIChat("m", "EXPERT")
            refused = False
        except SystemExit:
            refused = True
        os.environ["EXPERT_API_BASE"] = "https://api.openai.com/v1"
        allowed = llm_mod.APIChat("m", "EXPERT")
        os.environ.pop("EXPERT_API_KEY")
        os.environ["EXPERT_API_BASE"] = "http://localhost:8000/v1"
        local = llm_mod.APIChat("m", "EXPERT")
        try:
            llm_mod.APIChat("m", "LLM")
            needs_base = False
        except SystemExit:
            needs_base = True
        ok = default.host == "openrouter.ai" and default.key == "test-openrouter" \
            and refused and allowed.key == "test-openai" and local.key == "" and needs_base
    finally:
        llm_mod.read_env_file = real_env_file
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    check("keys: the expert's address defaults to OpenRouter and takes OPENROUTER_API_KEY "
          "only there; the OpenAI key is refused for any host but api.openai.com; another "
          "server gets no key unless one is set for it; the student's model needs its own "
          "address", ok)

    # ------------------------------------------------------------ parity with common/
    parent = os.path.dirname(config.HERE)
    if not os.path.isdir(os.path.join(parent, "common")):
        print("SKIP  comparison with the shared common/ package (not present next to "
              "this folder)")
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
