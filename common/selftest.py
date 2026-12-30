"""Checks the dataset and the shared environment, and writes what it measured.

    python -m common.selftest

No model and no GPU: about a minute on a laptop. Run it once after fetching the data and
again after any change under common/. Every check prints PASS or FAIL; the measurements
(including the dataset oddities worth knowing before reading a results table) go to
data/audit_report.json.
"""
import ast
import collections
import hashlib
import json
import os
import sys
import tempfile

from common import data, meeting, oracle, prompts, runlog, verifier
from common.mock_llm import MockChat

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(ok)
    print("%s  %s%s" % ("PASS" if ok else "FAIL", name, ("  - " + detail) if detail else ""))


def scripted_meeting(scenario, llm, cfg=None, second_turn=True):
    """Chair asks at every free turn, settles when it must."""
    m = meeting.Meeting(scenario, llm, cfg)
    decisions = 0
    while True:
        state = m.advance()
        if state == "done":
            break
        if state == "closing":
            m.chair_settle()
            break
        decisions += 1
        m.chair_speak("Ask for what you need.")
    return m, decisions


def _tests_whole_value(node):
    """"exact": a field has to equal one fixed string. "length": the commitments, or the
    whole of a field, have to have one fixed length. The tolerant number tests of this
    dataset (v[0] == "6" and ... and (len(v) == 1 or no digit follows)) are neither."""
    op, left, right = node.ops[0], node.left, node.comparators[0]
    if isinstance(op, ast.Eq) and isinstance(left, ast.Call) \
            and getattr(left.func, "id", "") == "len":
        return "length" if not isinstance(left.args[0], ast.Name) \
            or left.args[0].id in verifier.ALLOWED_NAMES else None
    if isinstance(op, ast.Eq):
        spelled = isinstance(left, ast.Subscript) and isinstance(left.slice, ast.Constant) \
            and isinstance(left.slice.value, int)
        return None if spelled else "exact"
    if isinstance(op, ast.In) and isinstance(right, (ast.Tuple, ast.List)):
        return "exact"
    return None


def main():
    rows = data.load_all()
    ids = data.split_ids()
    by_uid = {s["uid"]: s for s in rows}
    report = {"dataset": data.DATASET, "dataset_sha256": data.fingerprint(),
              "n_scenarios": len(rows)}

    # ------------------------------------------------------------ data and split
    check("1100 scenarios, 100 per domain",
          len(rows) == 1100 and set(collections.Counter(
              s["domain"] for s in rows).values()) == {100})
    sizes = {k: len(v) for k, v in ids.items()}
    check("split is train 720 / valid 45 / test_seen 135 / test_unseen 200", sizes == {
        "train": 720, "valid": 45, "test_seen": 135, "test_unseen": 200}, str(sizes))
    with open(data.SPLIT_FILE, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    check("the split is the dataset's own train / val / test files, and data/split.json is "
          "the file every baseline uses (sha256)",
          ids == data.file_split() and sha == data.SPLIT_SHA256, "found %s" % sha)
    flat = [u for v in ids.values() for u in v]
    check("every scenario is in exactly one split",
          len(flat) == len(set(flat)) == len(rows))
    train_domains = {by_uid[u]["domain"] for u in ids["train"] + ids["valid"]}
    check("the two unseen domains never appear in train or valid",
          not train_domains & set(data.UNSEEN_DOMAINS)
          and {by_uid[u]["domain"] for u in ids["test_unseen"]} == set(data.UNSEEN_DOMAINS))
    report["split"] = sizes

    # ------------------------------------------------------------ structure
    bad = []
    for s in rows:
        agents = {a["agent_id"] for a in s["agents"]}
        order = s["interaction_config"]["turn_order"]
        if set(order) != agents or len(order) != len(agents):
            bad.append("%s: turn_order is not each participant once" % s["uid"])
        if order[0] != s["decision_maker"]:
            bad.append("%s: the chair is not first in turn_order" % s["uid"])
        for aid in agents:
            owned = set(prompts.owned_facts(s, aid))
            seen = set(s["views"][aid]) & set(s["private_facts"])
            if owned != seen:
                bad.append("%s: %s's view is not exactly its own facts" % (s["uid"], aid))
        need = meeting.required_reveals(s)
        if any(s["private_facts"][f]["owner"] == s["decision_maker"] for f in need):
            bad.append("%s: a chair-owned fact must be revealed" % s["uid"])
        if need - set(s["private_facts"]):
            bad.append("%s: a check names a fact that does not exist" % s["uid"])
        decisive = {d["fact_id"] for d in s["decisive_facts"]}
        decoys = set(s["decoy_facts"])
        if not decoys or decoys & decisive or (decoys | decisive) - set(s["private_facts"]):
            bad.append("%s: decoy_facts and decisive_facts" % s["uid"])
        if need - decisive:
            bad.append("%s: a fact that must be revealed is not decisive" % s["uid"])
        if any(f["c_f"] not in (1, 2, 3, 4, 5) for f in s["private_facts"].values()):
            bad.append("%s: c_f outside 1-5" % s["uid"])
    check("scenario structure (order, views, fact ownership; decoys are never decisive, "
          "every fact to reveal is decisive and held by a participant other than the chair)",
          not bad, "; ".join(bad[:3]))

    # ------------------------------------------------------------ checks and verifier
    n_checks, rejected = 0, []
    for s in rows:
        for block in ("content_checks", "provenance_checks"):
            for cid, expr in s[block].items():
                n_checks += 1
                try:
                    verifier.validate_check(expr)
                except (ValueError, SyntaxError) as e:
                    rejected.append("%s %s: %s" % (s["uid"], cid, e))
    check("all %d check expressions pass the safety whitelist" % n_checks, not rejected,
          "; ".join(rejected[:2]))

    unsolved, weak = [], []
    for s in rows:
        gold, revealed, problems = oracle.solve(s)
        if problems or not verifier.score(s, gold, revealed)["success"]:
            unsolved.append(s["uid"])
        if verifier.score(s, None, revealed)["checks_passed"] != 0:
            weak.append("%s: no settlement scored above zero" % s["uid"])
        if verifier.score(s, gold, set())["prov_passed"] == \
                len(s["provenance_checks"]):
            weak.append("%s: provenance passes with nothing revealed" % s["uid"])
    check("every scenario has an answer that passes all of its checks", not unsolved,
          str(unsolved[:5]))
    check("no settlement scores zero; the right answer with nothing revealed fails "
          "provenance", not weak, "; ".join(weak[:3]))

    # ------------------------------------------------------------ prompts leak nothing
    leaks = []
    for s in rows:
        secret = list(s["content_checks"].values()) + list(s["provenance_checks"].values()) \
            + list(s["acceptance_conditions"]) + [d["why"] for d in s["decisive_facts"]] \
            + [x["c_f_reason"] for x in s["private_facts"].values()]
        for a in s["agents"]:
            aid = a["agent_id"]
            if aid == s["decision_maker"]:
                text = prompts.chair_turn(s, {}, [], "x")[1]["content"] + \
                    prompts.chair_settle(s, {}, [])[1]["content"]
            else:
                text = prompts.advisor_turn(s, aid, {}, [])[1]["content"]
            for fid, fact in s["private_facts"].items():
                if fact["owner"] != aid and fact["text"] in text:
                    leaks.append("%s: %s sees %s" % (s["uid"], aid, fid))
                if fact["owner"] != aid and (fact["trigger"] in text
                                             or fact["motive"] in text):
                    leaks.append("%s: %s sees the trigger/motive of %s" % (s["uid"], aid, fid))
            # many facts end with an acceptance condition word for word ("So the desk must
            # receive a commitment to ..."): what the viewer's own facts say is no leak
            own = {s["private_facts"][f]["text"] for f in prompts.owned_facts(s, aid)}
            if any(x and x in text and not any(x in seen for seen in own) for x in secret):
                leaks.append("%s: %s sees part of the answer key" % (s["uid"], aid))
    check("no prompt shows another participant's unrevealed fact or the answer key",
          not leaks, "; ".join(leaks[:3]))

    # ------------------------------------------------------------ the turn protocol
    perfect = MockChat(perfect=True)
    decisions, turns_over, unsettled, not_solved, silent = \
        collections.Counter(), [], [], [], []
    for s in rows:
        m, n = scripted_meeting(s, perfect)
        decisions[n] += 1
        rec = m.record()
        if m.t > m.cap:
            turns_over.append(s["uid"])
        if not rec["summary"]["settled"]:
            unsettled.append(s["uid"])
        if not rec["summary"]["success"]:
            not_solved.append(s["uid"])
        spoke = {t["speaker"] for t in m.transcript}
        if spoke != {a["agent_id"] for a in s["agents"]}:
            silent.append(s["uid"])
    check("no meeting runs past its turn_cap", not turns_over, str(turns_over[:3]))
    check("every participant speaks at least once before the settlement", not silent,
          str(silent[:3]))
    check("a perfectly played meeting is Solved in all 1100 scenarios "
          "(so the protocol can reach 100%)", not not_solved and not unsettled,
          "%d not solved" % len(not_solved))
    report["free_chair_turns_per_meeting"] = dict(sorted(decisions.items()))

    bad = []
    free = meeting.MeetingConfig(max_reveals_per_turn=0)
    free_solved = 0
    for s in rows:
        m, _ = scripted_meeting(s, MockChat(seed=1))
        if any(len(t["reveal"]) > 1 for t in m.transcript):
            bad.append("%s: two reveals in one turn" % s["uid"])
        aid = next(a["agent_id"] for a in s["agents"] if a["agent_id"] != s["decision_maker"]
                   and len(prompts.owned_facts(s, a["agent_id"])) > 1)
        two = prompts.owned_facts(s, aid)[:2]

        class Both:
            def chat(self, messages, **kw):
                return [json.dumps({"say": "x", "reveal": two})]

        for cfg, want in ((None, two[:1]), (free, two)):
            m = meeting.Meeting(s, Both(), cfg)
            m._advisor_turn(aid)
            if list(m.revealed) != want or len(m.problems) != 2 - len(want):
                bad.append("%s: %s accepted of %s" % (s["uid"], list(m.revealed), two))
        texts = [prompts.advisor_turn(s, aid, {}, [], max_reveals=n)[1]["content"]
                 for n in (1, 0)]
        if ["at most one fact" in x for x in texts] != [True, False]:
            bad.append("%s: the prompt does not state the limit" % s["uid"])
        free_solved += scripted_meeting(s, perfect, free)[0].record()["summary"]["success"]
    check("one reveal per turn, the main environment's rule: the prompt says so, a reply "
          "that names two gets the first and a logged problem; --max_reveals_per_turn 0 "
          "lifts the limit, and every scenario is solvable that way too",
          not bad and free_solved == len(rows), "; ".join(bad[:3]))
    report["reveals_per_turn"] = meeting.MeetingConfig().max_reveals_per_turn
    report["solvable_with_one_reveal_per_turn"] = len(rows) - len(not_solved)
    report["solvable_without_a_limit"] = free_solved

    # ------------------------------------------------------------ runs of another dataset
    with tempfile.TemporaryDirectory() as tmp:
        def refused(call):
            try:
                call()
            except SystemExit as e:
                return "version of the dataset" in str(e) or "on this dataset" in str(e)
            return False

        now = runlog.Run(tmp, "s", "now", {})
        now.save_json("results.json", {})
        for name in ("old", "old_unfinished"):
            os.makedirs(os.path.join(tmp, "runs", "s", name))
            with open(os.path.join(tmp, "runs", "s", name, "config.json"), "w") as f:
                json.dump({"dataset_commit": "448233552979", "config": {}}, f)
        old = os.path.join(tmp, "runs", "s", "old", "results.json")
        with open(old, "w") as f:
            f.write("{}")
        os.utime(old, (2e9, 2e9))                               # the newest by far
        check("a run made on another version of the dataset is never resumed, named or "
              "picked as the latest",
              refused(lambda: runlog.Run(tmp, "s", "old_unfinished", {}))
              and refused(lambda: runlog.find_run(tmp, "s", "old"))
              and runlog.find_run(tmp, "s") == now.dir)

    # ------------------------------------------------------------ measurements
    roles = collections.Counter()
    exact, length = [], []
    for s in rows:
        r = meeting.fact_roles(s)
        for fid, role in r.items():
            who = "chair" if s["private_facts"][fid]["owner"] == s["decision_maker"] \
                else "advisor"
            roles["%s / %s" % (who, role)] += 1
        for cid, expr in s["content_checks"].items():
            kinds = {_tests_whole_value(n) for n in ast.walk(ast.parse(expr, mode="eval"))
                     if isinstance(n, ast.Compare)}
            if "exact" in kinds:
                exact.append("%s %s" % (s["uid"], cid))
            if "length" in kinds:
                length.append("%s %s" % (s["uid"], cid))
    caps = collections.Counter(s["interaction_config"]["turn_cap"] - s["num_agents"]
                               for s in rows)
    report.update({
        "participants": dict(sorted(collections.Counter(
            s["num_agents"] for s in rows).items())),
        "private_facts_per_scenario_mean": round(
            sum(len(s["private_facts"]) for s in rows) / len(rows), 2),
        "fact_kinds": dict(sorted(roles.items())),
        "facts_that_must_be_revealed_per_scenario": dict(sorted(collections.Counter(
            len(meeting.required_reveals(s)) for s in rows).items())),
        "turn_cap_minus_participants": dict(sorted(caps.items())),
        "turn_cap_minus_facts_that_must_be_revealed": dict(sorted(collections.Counter(
            s["interaction_config"]["turn_cap"] - len(meeting.required_reveals(s))
            for s in rows).items())),
        "content_checks": sum(len(s["content_checks"]) for s in rows),
        "provenance_checks": sum(len(s["provenance_checks"]) for s in rows),
        "checks_needing_an_exact_string": sorted(set(exact)),
        "checks_needing_an_exact_length": sorted(set(length)),
    })
    path = os.path.join(data.DATA_DIR, "audit_report.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)

    print("\nfree chair turns per meeting: %s" % report["free_chair_turns_per_meeting"])
    print("checks that need an exact string: %d (in %d scenarios); an exact length: %d"
          % (len(set(exact)), len({e.split()[0] for e in exact}), len(set(length))))
    print("measurements written to %s" % path)
    print("\n%d of %d checks passed" % (sum(RESULTS), len(RESULTS)))
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
