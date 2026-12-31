"""check.py - torch-free checks. Run it before copying the folder to the GPU machine.

    python check.py

Nothing here loads a model. It checks the settings, the data, the grading, every reward rule,
the notes, the prompts (what each reader may see), and runs whole meetings through
env.run_batch with scripted models. If E5's saved test meetings are next to this folder, it
also replays the reward tricks on them. Exits non-zero if anything fails.
"""

from __future__ import annotations

import ast
import collections
import json
import os
import random
import re
import sys

import config
import env
import notes
import prompts
import rl
import softmatch

FAILS = []


def ok(cond, msg):
    print("  [{}] {}".format("ok" if cond else "FAIL", msg))
    if not cond:
        FAILS.append(msg)


def stub_scorer(pairs):
    """A scorer that calls everything a match: (P, R, F) = 1.0 for every pair."""
    return [(1.0, 1.0, 1.0) for _ in pairs]


def main():
    softmatch.set_scorer(stub_scorer)

    print("\n1. CONFIG")
    R = config.REWARD
    ok((R.SUCCESS, R.DECISION, R.COMMITMENT, R.PROVENANCE, R.COMPLETE, R.COMPLETE_POW, R.TURN)
       == (1.0, 0.3, 0.3, 0.3, 0.5, 4, -0.01) and R.SUCCESS > -R.TURN * config.ENV.TURN_CAP_FIXED,
       "R_DM = S + 0.3 Cd + 0.3 Cm + 0.3 P + 0.5 Q^4; a success beats any failure at any length")
    ok((R.DECOY, config.COST.LAMBDA, config.SETTLE.N_TRAIN, config.SETTLE.N_EVAL)
       == (0.05, 0.08, 8, 1), "decoy 0.05, lambda 0.08, 8 settlements in training, 1 at test")
    ok(config.AGENT.LORA_DROPOUT == 0.0, "participant LoRA dropout is 0")
    H = config.SCHED
    ok(H.PHASES == ["router", "agent", "dm"] * 2 and H.LABELS == ["1", "2a", "2b", "3", "4a", "4b"]
       and H.MEETINGS == 4, "rounds: 1 router, 2a participants, 2b DM, 3 router, 4a, 4b; 4 meetings")
    ok(config.HW.ROLLOUT_BATCH >= max(H.SCENARIOS_PER_STEP[p] for p in ("router", "agent"))
       * config.GRPO.GROUP_SIZE,
       "one rollout call per optimiser step")
    # token_lengths.py measures the real prompts on the GPU machine (param/setup.sh runs it).
    E = config.ENV
    ok(E.TURN_CAP_FIXED == 12 and E.DM_OPENS and E.LAST_TURN_HANDOVER and not config.MATCH.SOFT
       and config.PROMPT.MAX_HISTORY_LINES is None,
       "meeting rules of E5: 12 turns, DM opens, checks as written, full history")

    print("\n2. DATA")
    tr = env.load_scenarios(config.DATA.TRAIN_PATH)
    va = env.load_scenarios(config.DATA.VAL_PATH)
    te = env.load_scenarios(config.DATA.TEST_PATH)
    ok((len(tr), len(va), len(te)) == (720, 45, 335),
       "train/val/test = {}/{}/{} (want 720/45/335)".format(len(tr), len(va), len(te)))
    u = [set(s.uid for s in x) for x in (tr, va, te)]
    ok(not (u[0] & u[1] or u[0] & u[2] or u[1] & u[2]), "no uid overlap between splits")
    g = collections.Counter(s.eval_group for s in te)
    ok(g == {"seen": 135, "unseen": 200}, "test groups {}".format(dict(g)))
    ok(not ({s.domain for s in tr} & {s.domain for s in te if s.eval_group == "unseen"}),
       "unseen domains never appear in train")
    pfs = [pf for s in tr + va + te for pf in s.private_facts.values()]
    ok(all(isinstance(pf.get("c_f"), int) and 1 <= pf["c_f"] <= 5 and pf.get("c_f_reason")
           for pf in pfs), "E2: every private fact has c_f in 1..5 and a reason "
       "({} facts, mean c_f {:.2f})".format(len(pfs), sum(pf["c_f"] for pf in pfs) / len(pfs)))
    shown = [prompts.build_agent_prompt(s, a, "", [], set(), ["free", "reveal"], 1, 7)
             for s in tr[:20] for a in s.agent_ids]
    shown += [prompts.PROFILES["teacher"].notes_prompt(s, "", [], set(), None) for s in tr[:20]]
    reasons = [pf["c_f_reason"] for s in tr[:20] for pf in s.private_facts.values()]
    ok(not any("c_f" in u or any(r in u for r in reasons) for u in shown),
       "E2: no participant or teacher prompt shows c_f or its reason")

    print("\n3. CHECKS")
    allsc = tr + va + te
    bad = 0
    for s in allsc:
        for blk in ("content_checks", "provenance_checks"):
            for e in getattr(s, blk).values():
                try:
                    env._compiled(e)
                    softmatch.soft_code(e, env.validate_check)
                except Exception:                               # noqa: BLE001
                    bad += 1
    ok(bad == 0, "every check validates and compiles strict and soft ({} bad)".format(bad))
    nreq = [len(s.required_fact_ids()) for s in allsc]
    ntrap = [len(s.trap_fact_ids()) for s in allsc]
    ok(min(nreq) > 0 and min(ntrap) > 0, "every scenario has required facts (mean {:.2f}) "
       "and trap facts (mean {:.2f})".format(sum(nreq) / len(nreq), sum(ntrap) / len(ntrap)))
    ok(all(s.required_fact_ids() == {d["fact_id"] for d in s.decisive_facts
                                     if s.private_facts[d["fact_id"]]["owner"]
                                     != s.decision_maker} for s in allsc),
       "E5 data: required facts = the decisive facts the decision-maker does not own")
    ok(all(not (s.required_fact_ids() & s.trap_fact_ids()) for s in allsc),
       "no fact is both required and a trap")

    ok(all(re.fullmatch(r"A[1-9]", a) for s in allsc for a in s.agent_ids),
       "every agent id is A1..A9 (the router chooses one digit)")
    ok(all(need and need <= set(s.private_facts) for s in allsc for need in s.deciding.values()),
       "every content check names the facts that decide it")
    ok(all(f is None or f in s.settlement_schema["decisions"]
           for s in allsc for f in s.check_field.values())
       and all(("commitments" in s.content_checks[c]) == (f is None)
               for s in allsc for c, f in s.check_field.items()),
       "every content check reads one decision field, or the commitments")
    blank = [env.grade_batch([(s, {"decisions": {}, "commitments": [], "x": 1}, set())])[0][0]
             for s in allsc]
    ok(not any(any(b.values()) for b in blank), "no content check passes on empty notes")
    ok(max(sum(f is None for f in s.check_field.values()) for s in allsc)
       <= config.REWARD.MAX_COMMITMENTS, "no scenario needs more commitments than are graded")

    print("\n4. SOFT MATCHING (off since E4v2; tested so it can be switched on)")
    config.MATCH.SOFT = True
    m = softmatch.MATCHER

    def soft(expr, settlement, revealed=()):
        sc = env.Scenario(scenario_id="t", agents=[{"agent_id": "A1"}], decision_maker="A1",
                          content_checks={"C": expr})
        return env.grade_batch([(sc, settlement, set(revealed))])[0]

    dec = lambda d: {"decisions": d}                            # noqa: E731

    def eq(lit, val):
        return soft("decisions.get('x', '') == {!r}".format(lit), dec({"x": val}))

    def inn(lit, val):
        return soft("{!r} in decisions.get('x', '')".format(lit), dec({"x": val}))

    for f, lit, val in ((eq, "4pm today", "Today 4pm"), (eq, "4pm today", "today at 4 pm"),
                        (eq, "Tuesday 09:00", "tuesday 9:00"),
                        (inn, "two-week extension", "an extension of two weeks"),
                        (inn, "Halvorsen Drivetrain", "Halvorsen Drive-train Ltd"),
                        (inn, "remote work", "working remotely"),
                        (inn, "$9,000", "9000 dollars")):
        before = m.scored
        c, _p, cx, _px = f(lit, val)
        ok(c["C"] and not cx["C"] and m.scored == before,
           "word test: {!r} ~ {!r} (soft pass, strict fail, no scorer call)".format(lit, val))
    c, _p, cx, _px = soft("'Monday' in decisions.get('d', '')", dec({"d": "monday 15:00"}))
    ok(c["C"] and not cx["C"], "case-insensitive containment")
    for lit, val in (("Monday", "Friday"), ("Room B", "Room C"), ("Vendor A", "Vendor B"),
                     ("full refund", "partial refund"),
                     ("increase the budget", "decrease the budget"),
                     ("$9,000", "$8,000 available"), ("Tuesday 09:00", "Tuesday 10:00")):
        c, *_ = inn(lit, val)
        ok(not c["C"], "guard: {!r} never matches {!r}, even with a scorer that says "
                       "1.0".format(lit, val))
    before = m.scored
    c, _p, cx, _px = inn("full refund", "complete reimbursement")
    ok(c["C"] and not cx["C"] and m.scored == before + 1,
       "two words missing: BERTScore decides (stub says yes)")
    config.MATCH.BERT = False
    c, *_ = inn("full refund", "complete reimbursement of the fee")
    config.MATCH.BERT = True
    ok(not c["C"], "MATCH.BERT = False: no model step")
    cl = softmatch.clauses("Halvorsen Drivetrain Ltd, delivery Friday 15:00 and invoice")
    ok(cl[0].startswith("Halvorsen") and "Halvorsen Drivetrain Ltd" in cl
       and "delivery Friday 15:00" in cl and "invoice" in cl
       and softmatch.clauses("Room B") == ["Room B"],
       "E2 EmbeddingGemma: `in` scores the whole value and each clause {}".format(cl))
    ok(config.MATCH.SCORER in ("embeddinggemma", "bertscore")
       and (config.MATCH.SCORER != "embeddinggemma" or 0.816 < config.MATCH.THRESHOLD < 0.880),
       "scorer {} {} >= {} (EmbeddingGemma: between the measured 0.816 non-match and "
       "0.880 match)".format(config.MATCH.SCORER, config.MATCH.MODEL, config.MATCH.THRESHOLD))
    c, *_ = soft("'1200' not in decisions.get('r', '')", dec({"r": "$120 per month"}))
    ok(c["C"], "'1200' not in '$120 per month' stays exact (passes)")
    sc = env.Scenario(scenario_id="t", agents=[{"agent_id": "A1"}], decision_maker="A1",
                      provenance_checks={"P": "'PF2' in revealed and 'PF2' in "
                                              "justification_fact_ids"})
    _c, p, _cx, px = env.grade_batch([(sc, {"justification_fact_ids": ["pf2"]}, {"PF2"})])[0]
    ok(not p["P"] and not px["P"], "fact ids stay exact ('pf2' is not 'PF2')")
    expr = ("any(('depot stores' in c.get('target', '')) and ('purchase order Monday' in "
            "c.get('detail', '')) for c in commitments)")
    c, _p, cx, _px = soft(expr, {"commitments": [{"target": "Depot Stores",
                                                   "detail": "file the Monday PO by "
                                                             "15:00"}]})
    ok(c["C"] and not cx["C"], "soft functions resolve inside a generator body; the "
       "fixed-point loop scores a pair behind a short-circuit")
    ok(m.scored > 0, "pairs were sent to the scorer ({})".format(m.scored))

    # E2: the three grades. With the stub scorer BERTScore passes whatever reaches it.
    m.cache.clear(); m.pending.clear()
    lit, para = "refurbished exchange assembly", "rebuilt swap unit"
    m.bert_on = False
    nb = (m.soft_in(lit, para), m.soft_in("4pm today", "today at 4 pm"),
          m.soft_in("Monday", "Friday"))
    m.bert_on = True
    m.soft_in(lit, para); m.flush()
    sb = (m.soft_in(lit, para), m.soft_in("Monday", "Friday"))
    ok(nb == (False, True, False) and sb == (True, False) and lit not in para,
       "E2 tiers: exact fails, the word test wins '4pm today', only BERTScore wins a "
       "multi-word paraphrase, and Monday/Friday fails every tier")

    config.MATCH.SOFT = False
    c, *_ = soft("any('6' in v for v in [decisions.get('n', '')])", dec({"n": 6}))
    ok(c["C"], "a number written without quotes is graded as text")
    c, *_ = soft("sum(['a' in v for v in ['a']]) >= 1", dec({"n": 6}))
    ok(c["C"], "the grader has sum()")

    run_rules(te)

    print("\n6. PROMPTS")
    s = next(x for x in tr if x.scenario_id == "defense_1") if any(
        x.scenario_id == "defense_1" for x in tr) else tr[0]
    bud = {a: 3 for a in s.agent_ids}
    route = prompts.PROFILES["student"].route_prompt(s, "", [], set(), bud, 1, 7)
    ins_s = prompts.PROFILES["student"].notes_prompt(s, "", [], set(), None)
    ins_t = prompts.PROFILES["teacher"].notes_prompt(s, "", [], set(), None)
    priv = [v.get(k) for v in s.private_facts.values() for k in ("text", "motive")
            if v.get(k)]
    pers = [a.get("personality") for a in s.agents if a.get("personality")]
    ok(not any(h in route or h in ins_s for h in priv + pers),
       "router student prompts contain no fact text, motive or personality")
    ok(all(v["text"] in ins_t for v in s.private_facts.values()),
       "teacher notes prompt contains every fact")
    block = prompts.PRIVILEGED_NOTES_RULE.format(facts=prompts.fmt_all_private(s, set()))
    ok(ins_t.replace(block, "") == ins_s, "student and teacher differ by exactly one block")
    non_dm = next(a for a in s.agent_ids if a != s.decision_maker and s.owned_facts(a))
    ap = prompts.build_agent_prompt(s, non_dm, "", [], set(), ["free", "reveal"], 1, 7)
    own = s.owned_facts(non_dm)
    others = [f for f in s.private_facts if f not in own]
    ok(all(s.private_facts[f]["motive"] in ap for f in own) == config.PROMPT.SHOW_MOTIVES,
       "participant sees its own motives (SHOW_MOTIVES={})".format(config.PROMPT.SHOW_MOTIVES))
    ok(not any(s.private_facts[f]["text"] in ap or s.private_facts[f]["motive"] in ap
               for f in others), "participant sees no other participant's fact or motive")
    ok(("[YOUR TRAITS]" in ap) == config.PROMPT.SHOW_TRAITS, "traits block as configured")
    ok("strongly prefer REVEAL" not in ap, "ICLR reveal nudge is gone")
    dm = s.decision_maker
    turn = prompts.build_agent_prompt(s, dm, "", [], set(), ["free", "reveal", "settle"], 5, 7)
    op = prompts.build_agent_prompt(s, dm, "", [], set(), ["free", "reveal"], 1, 12)
    st = prompts.build_agent_prompt(s, dm, "", [], set(), ["settle"], 12, 1)
    ok("[WHEN TO SETTLE]" in turn and "[HOW TO WRITE THE SETTLEMENT]" not in turn + op + ap
       and '{"action": "settle"}' in turn, "in the meeting the DM only chooses to settle")
    ok("[HOW TO WRITE THE SETTLEMENT]" in st and "reveal is available" not in st
       and "Never write more than 6" in st and "[OPENING TURN]" not in st,
       "the settlement prompt has the full guide and the six-commitment limit")
    ok("being on the record" not in st and "did not list counts as not used." in st,
       "E4's citation wording")
    ok("[OPENING TURN]" in op and "[OPENING TURN]" not in turn + ap,
       "opening-turn notice only on the opening turn")
    seen = [route, ins_s, ins_t, ap, turn, op, st]
    ok(not any(re.search(r"decoy|\btrap|c_f|reward", x, re.I) for x in seen),
       "no prompt mentions decoys, costs or rewards")
    ok(all(prompts.build_notes_prompt(s, "", [], {f}, f).count(v["text"]) == 2
           for f, v in s.private_facts.items()), "an update prompt names the new fact")

    print("\n7. EPISODES (scripted router and agents)")
    run_scripted(te[:8])
    run_stalling(te[8:14])

    print("\n" + ("ALL CHECKS PASSED" if not FAILS else "{} FAILED:\n  - {}".format(
        len(FAILS), "\n  - ".join(FAILS))))
    sys.exit(1 if FAILS else 0)


def run_rules(te):
    """The new rules one by one, on a real scenario and on E5's saved settlements."""
    print("\n5. REWARD, NOTES AND THE SAID-ALOUD RULE")
    R, N = config.REWARD, config.NOTES
    # the worked example the formula was agreed on: 5 decision, 3 commitment, 4 provenance checks
    field_of = {**{"d%d" % k: "f" for k in range(5)}, **{"m%d" % k: None for k in range(3)}}

    def score(d, m, p, decoys=0):
        return rl.dm_reward({**{"d%d" % k: k < d for k in range(5)},
                             **{"m%d" % k: k < m for k in range(3)}},
                            {"p%d" % k: k < p for k in range(4)}, decoys, field_of)[0]

    got = [round(score(*x), 3) for x in ((3, 1, 2), (4, 2, 3), (5, 2, 4), (5, 3, 4))]
    ok(got == [0.461, 0.823, 1.153, 2.4], "R_DM of the worked example: {}".format(got))
    ok(abs(score(5, 3, 4, 1) - 2.35) < 1e-9 and abs(score(5, 3, 4, 2) - 2.3) < 1e-9,
       "all checks passed with 1 decoy cited = 2.35, with 2 = 2.3: S and Q^4 are kept")
    ok(rl.dm_reward({}, {}, 0, field_of)[0] == 0.0, "an unreadable settlement = 0")
    ok(abs(rl.group_reward([1.0, 0.5], 12) - (0.75 - 0.12)) < 1e-9,
       "R_group = mean R_DM - 0.01 x turns")

    s = next(x for x in te if sum(v is None for v in x.check_field.values()) >= 1)
    keys = list(s.settlement_schema["decisions"])
    M = notes.Notes(keys)
    fact = sorted(s.required_fact_ids())[0]
    hidden = sorted(set(s.private_facts) - {fact})[0]
    seed = notes.check_update({"fields": {keys[0]: {"value": "old", "from": "plan"}}})
    M1, c1 = notes.merge(M, seed, set())
    M2, _ = notes.merge(M1, notes.check_update(
        {"fields": {keys[0]: {"value": "new", "from": fact}}}), {fact})
    M3, c3 = notes.merge(M2, seed, {fact})
    M4, _ = notes.merge(M1, notes.check_update(
        {"fields": {keys[0]: {"value": "guess", "from": hidden}}}), {fact})
    ok(c1 == 1 and not M1.settled(keys[0]) and M2.settled(keys[0]) and c3 == 0
       and M3.fields[keys[0]]["value"] == "new" and not M4.settled(keys[0]),
       "notes: a revealed fact settles a field; a plan value never replaces it; a hidden or "
       "unknown fact id settles nothing")
    ok(notes.check_update(None) is None and notes.check_update({"insight": "x"}) is None
       and notes.check_update({"fields": []}) == {"fields": {}, "actions": [], "ask": ""}
       and notes.check_update({"fields": ["x"]}) is None
       and notes.check_update({"fields": {"a": "UNKNOWN"}, "actions": []})["fields"] == {},
       "notes: broken shapes are format failures, UNKNOWN is not a value")
    act = lambda d: {"actions": [{"target": "T", "detail": d, "from": fact}]}   # noqa: E731
    A1, _ = notes.merge(M, notes.check_update(act("one")), {fact})
    A2, _ = notes.merge(A1, notes.check_update(act("two")), {fact})
    A3, _ = notes.merge(M, notes.check_update(act("x")), set())
    ok([a["detail"] for a in A2.actions] == ["two"] and not A3.actions,
       "notes: a fact's actions are replaced, not piled up; none without a revealed fact")
    U = notes.mark_unmerged(M, fact)
    ok(s.private_facts[fact]["text"] in U.render(s.private_facts)
       and not notes.merge(U, notes.check_update(act("x")), {fact})[0].unmerged,
       "notes: a fact whose update failed is shown as it is until it is worked in")

    every = set(s.private_facts)
    ok(env.notes_score(s, M, set()) == 0.0 and env.notes_score(s, M, every) == N.LEFT_OPEN,
       "notes score: empty notes = 0 while nothing can be decided, {} once all is on the "
       "record".format(N.LEFT_OPEN))
    decoy = sorted(s.trap_fact_ids())[0]
    D, _ = notes.merge(M, notes.check_update({"actions": [
        {"target": "T", "detail": "x", "from": decoy}]}), every)
    W, _ = notes.merge(M, notes.check_update(
        {"fields": {k: {"value": "zzz", "from": fact} for k in keys}}), every)
    ok(env.notes_score(s, D, every) < N.LEFT_OPEN and env.notes_score(s, W, every) < N.LEFT_OPEN,
       "notes score: wrong values and needless actions score below leaving fields open")

    # Facts with fewer than 4 private words are skipped on purpose (nearly all their words are
    # public already, so a hit would be chance). They are side facts and decoys, not needed ones.
    hits = collections.defaultdict(list)
    for x in te[:120]:
        for f, v in x.private_facts.items():
            hits["needed" if f in x.required_fact_ids() else "side"].append(
                f in env.said_aloud(x, v["owner"], "Just so you know: " + v["text"], set()))
            b = next(a for a in x.agent_ids if a != v["owner"])
            hits["not its own"].append(bool(env.said_aloud(x, b, v["text"], set())))
    rate = {k: sum(v) / len(v) for k, v in hits.items()}
    ok(rate["needed"] > 0.98 and rate["side"] > 0.85 and rate["not its own"] < 0.05,
       "said aloud: a quoted fact is caught in {needed:.1%} (needed) and {side:.1%} (side facts); "
       "another agent's fact is charged in {not its own:.1%}".format(**rate))
    ok(not env.said_aloud(s, s.fact_owner(fact), s.private_facts[fact]["text"], {fact}),
       "said aloud: a fact already on the record costs nothing more")

    # ---- the tricks that beat the plain reward, on E5's saved meetings (if they are here) ----
    p = os.path.join(config.HERE, "..", "E5", "results", "runs", "E5", "eval",
                     "trained_episodes.jsonl")
    if not os.path.isfile(p):
        print("       (E5's saved meetings are not here: trick test skipped)")
        return
    S = {x.uid: x for x in te}
    eps = [json.loads(l) for l in open(p, encoding="utf-8")]
    eps = [(S[e["uid"]], e["settlement"], set(e["revealed"])) for e in eps if e["settlement"]]
    visible = lambda x, rev: sorted(rev | set(x.owned_facts(x.decision_maker)))  # noqa: E731

    def edited(cite, paste, honest=False):
        out = []
        for x, st, rev in eps:
            st = dict(st)
            if honest:
                own = {f for f in x.decisive_fact_ids() if x.fact_owner(f) == x.decision_maker}
                for k in ("justification_fact_ids", "credited_facts"):
                    st[k] = sorted((set(st.get(k) or []) | own) - x.trap_fact_ids())
            if cite:
                st["justification_fact_ids"] = st["credited_facts"] = visible(x, rev)
            if paste:
                t = [{"type": "do", "target": x.private_facts[f]["text"],
                      "detail": x.private_facts[f]["text"]} for f in visible(x, rev)]
                st["commitments"] = t if paste == "only" else (st.get("commitments") or []) + t
            out.append((x, st, rev))
        g = env.grade_settlements(out)
        return sum(y["reward"] for y in g) / len(g)

    honest = edited(False, False, honest=True)
    tricks = {"cite everything": edited(True, False), "paste everything": edited(False, True),
              "both": edited(True, True), "only pasted facts": edited(True, "only")}
    ok(max(tricks.values()) < honest, "guards: on E5's settlements honest citing earns {:.3f}, "
       "the tricks {}".format(honest, {k: round(v, 3) for k, v in tricks.items()}))


# ------------------------------------------------------------------
# scripted models: route to every holder of an unrevealed required fact, then the DM
# ------------------------------------------------------------------

class _Cfg:
    NOTES_MAX_TOKENS = AGENT_MAX_TOKENS = SETTLE_MAX_TOKENS = 1


class ScriptRouter:
    cfg = _Cfg
    broken = 0              # how many of the next notes answers come out as broken JSON

    def by_user(self, user):
        return self.by_desc[user.split("\n")[0][len("[MEETING] "):]]

    def choose_batch(self, users, options):
        return [self.plan(u, o) for u, o in zip(users, options)]

    def plan(self, user, avail):
        s = self.by_user(user)
        revealed = set(f for f in s.private_facts if "  {} (revealed by".format(f) in user)
        for f in sorted(s.required_fact_ids() - revealed):
            o = s.fact_owner(f)
            if o in avail and o != s.decision_maker:
                return o
        return s.decision_maker

    def write_batch(self, users, max_tokens, temperature=None):
        out = []
        for u in users:
            s, new = self.by_user(u), u.split("[NEW ON THE RECORD]\n")[1].split("\n")[0]
            f = new.split()[0] if "(revealed by" in new else None
            upd = {"fields": {s.check_field[c]: {"value": s.private_facts[f]["text"], "from": f}
                              for c, need in s.deciding.items()
                              if f in need and s.check_field[c]} if f else {},
                   "actions": [], "ask": "What else?"}
            raw = json.dumps(upd)
            if self.broken > 0 and f:
                self.broken -= 1
                raw = raw[:-9]
            out.append((raw, [1]))
        return out

    def release(self):
        pass


class StallRouter(ScriptRouter):
    """Never gives the decision-maker the floor, so only the last turn can."""

    def plan(self, user, avail):
        s = self.by_user(user)
        others = [a for a in avail if a != s.decision_maker]
        return others[0] if others else s.decision_maker


class ScriptAgent:
    cfg = _Cfg

    def __init__(self):
        self.calls = []             # (adapter, was it a settlement prompt)

    def generate_batch(self, users, system, max_new_tokens, who="agent", temperature=None):
        out = []
        for u in users:
            aid = u.split("\n")[0].split()[1]
            s = self.by_desc[u.split("[MEETING] ")[1].split("\n")[0]]
            hint = "reveal is available for: "
            mine = u.split(hint)[1].split("\n")[0].split(", ") if hint in u else []
            valid = u.split("[VALID ACTIONS THIS TURN]\n  ")[1].split("\n")[0].split(", ")
            self.calls.append((who, valid == ["settle"]))
            req = [f for f in mine if f in s.required_fact_ids()]
            if valid == ["settle"]:
                raw = json.dumps({"action": "settle", "settlement": {
                    "decisions": {k: "x" for k in s.settlement_schema["decisions"]},
                    "credited_facts": [], "commitments": [],
                    "justification_fact_ids": sorted(s.decisive_fact_ids())}})
                if len(self.calls) % 5 == 0:
                    raw = raw[:-3]                      # an unreadable settlement
            elif aid != s.decision_maker and req:
                raw = json.dumps({"action": "reveal", "fact_id": req[0], "content": "x"})
            elif aid == s.decision_maker and "settle" not in valid:
                own = [f for f in mine if f in s.decisive_fact_ids()]
                raw = json.dumps({"action": "reveal", "fact_id": own[0], "content": "x"}
                                 if own and s.uid % 2 else
                                 {"action": "free", "content": "What do you know?"})
            elif aid == s.decision_maker:
                raw = '{"action": "settle"}'
            else:
                f = (mine or [None])[0]                 # says its fact aloud instead
                raw = json.dumps({"action": "free", "content":
                                  s.private_facts[f]["text"] if f else "Nothing to add."})
            out.append((u, raw))
        return out

    def release(self):
        pass


def _pair(scens, cls):
    r, a = cls(), ScriptAgent()
    r.by_desc = a.by_desc = {s.description: s for s in scens}
    return r, a


def run_scripted(scens):
    r, a = _pair(scens, ScriptRouter)
    res = env.run_batch(scens, r, a, None, n_settle=1)
    sm = [x["summary"] for x in res]
    ok(all(x["required_frac"] == 1.0 and x["trap_revealed"] == 0 for x in sm),
       "every required fact was revealed, no decoy")
    ok(all(set(env.SUM_COLS) == set(x) for x in sm)
       and all(set(env.TURN_COLS) == set(y) for x in res for y in x["rows"]),
       "summary and turn rows have exactly the CSV columns")
    ok({k for k, _ in env.METRICS} <= set(env.SUM_COLS), "every reported metric exists")
    train_src = ast.parse(open(os.path.join(config.HERE, "train.py"), encoding="utf-8").read())
    agg = next(ast.literal_eval(n.value) for n in train_src.body if isinstance(n, ast.Assign)
               and getattr(n.targets[0], "id", "") == "AGG_KEYS")
    ok(set(agg) <= set(env.SUM_COLS), "every training-curve column exists")
    ok(all(x["turns_used"] == x["required_total"] + 2 and x["handover"] == 0 for x in sm),
       "turns = opening + one per required fact + settle")
    ok(all(y["rows"][0]["routed_agent"] == s.decision_maker and y["rows"][0]["route_forced"] == 1
           and "settle" not in y["rows"][0]["valid_actions"] for y, s in zip(res, scens)),
       "the DM opens and cannot settle")
    ok(set(a.calls) == {("agent", False), ("dm", True)},
       "the dm adapter writes every settlement and nothing else")
    ok(all(x["notes_updates"] == x["reveals"] for x in sm), "one notes update per reveal")
    ok(not any(x["agent_turns"] or x["route_turns"] or x["note_groups"]
               for x in res), "nothing is recorded for training at evaluation")

    random.seed(0)
    r, a = _pair(scens, ScriptRouter)
    r.broken = 3
    res = env.run_batch(scens, r, a, "router", n_settle=8)
    sm = [x["summary"] for x in res]
    ok(all(t["t"] > 0 and t["chosen"] in t["options"] for y in res for t in y["route_turns"])
       and all(len(y["route_turns"]) == x["turns_used"] - 1 for x, y in zip(sm, res)),
       "router samples: every choice but the opening, always a valid agent")
    ng = [g for y in res for g in y["note_groups"]]
    ok(ng and all(len(g) == config.NOTES.BRANCH and len({x["user"] for x in g}) == 1
                  for g in ng), "notes samples: {} groups of {} from one state".format(
                      len(ng), config.NOTES.BRANCH))
    ok(sum(x["notes_retried"] for x in sm) >= 1 and sum(x["notes_failed"] for x in sm) >= 0
       and any(t["train_reward"] == -1.0 for g in ng for t in g) or r.broken == 0,
       "a broken update is asked again ({}) and scores -1".format(
           sum(x["notes_retried"] for x in sm)))
    ok(all(s_["teacher_prompt"].replace(prompts.PRIVILEGED_NOTES_RULE.format(
        facts=prompts.fmt_all_private(s, set(re.findall(
            r"  (PF\d+) \(owner: \S+\) \[FORMALLY", s_["teacher_prompt"])))), "")
        == s_["student_prompt"] for s, y in zip(scens, res) for s_ in y["note_steps"]),
       "distillation: teacher prompt = student prompt + the privileged block, on every step")
    ok(all(x["n_settlements"] == 8 and abs(x["train_reward"] - (
        x["dm_reward"] + config.REWARD.TURN * x["turns_used"])) < 2e-4 for x in sm),
       "R_group = mean of 8 R_DM - 0.01 x turns")

    # round 2: phase a plays and saves the meetings, phase b only writes settlements for them
    r, a = _pair(scens, ScriptRouter)
    played = [x for g in env.run_groups(scens, r, a, 4, "agent", 8) for x in g]
    recs = json.loads(json.dumps([x["settle_record"] for x in played]))     # as read from disk
    a.calls = []
    four = [s for s in scens for _ in range(4)]
    res = env.settle_records(four, recs, r, a, 8)
    ok(len(res) == 4 * len(scens) and a.calls == [("dm", True)] * (32 * len(scens)),
       "2b: 4 saved meetings x 8 new settlements = 32 per scenario, by the dm adapter, and no "
       "meeting is played")
    ok(all(len(y["dm_group"]) == 8 and all(t["span"] for t in y["dm_group"])
           and {t["rendered_prompt"] for t in y["dm_group"]} == {x["settle_prompt"]}
           for x, y in zip(recs, res)), "2b: each group is 8 settlements of one saved meeting")
    ok(sum(y["summary"]["settle_unreadable"] for y in res) > 0
       and all(t["train_reward"] == 0 for y in res for t in y["dm_group"]
               if env.parse_settlement(t["generation"]) is None),
       "2b: unreadable settlements are kept and earn 0")
    ok(all(set(env.SUM_COLS) == set(y["summary"]) and all(
        x["summary"][k] == y["summary"][k] for k in ("turns_used", "required_frac", "cost_paid",
                                                     "notes_score")) for x, y in zip(played, res)),
       "2b: the meeting's own metrics are carried over, the settlement's are new")


def run_stalling(scens):
    """A router that never picks the decision-maker, and agents that say facts aloud."""
    r, a = _pair(scens, StallRouter)
    res = env.run_batch(scens, r, a, "agent", n_settle=2)
    sm = [x["summary"] for x in res]
    ok(all(x["turns_used"] == 12 and x["handover"] == 1 for x in sm),
       "a stalling meeting uses all 12 turns and the last one goes to the DM")
    ok(all(y["rows"][-1]["valid_actions"] == "settle" and y["rows"][-1]["settlement_raw"]
           for y in res), "on it the settlement is written, and saved raw")
    ok(sum(x["said_aloud"] for x in sm) > 0 and all(
        set(y["episode"]["said_aloud"]).isdisjoint(y["episode"]["revealed"])
        or x["said_never_revealed"] <= x["said_aloud"] for x, y in zip(sm, res)),
       "facts said aloud are recorded ({} in {} meetings)".format(
           sum(x["said_aloud"] for x in sm), len(sm)))
    good = turns_ok = True
    for s, y in zip(scens, res):
        out = set(y["episode"]["revealed"]) | set(y["episode"]["said_aloud"])
        for ag in s.agent_ids:
            want = y["train_reward"] - config.COST.LAMBDA * sum(
                (s.private_facts[f]["c_f"] - 1) / 4 for f in out if s.fact_owner(f) == ag)
            good &= abs(y["agent_rewards"][ag] - want) < 1e-3
        turns_ok &= all(t["train_reward"] == y["agent_rewards"][t["agent_id"]]
                        and t["executed_action"] != "INVALID" for t in y["agent_turns"])
        turns_ok &= len(y["agent_turns"]) == 11
    ok(good, "R_i = R_group - {} x sum (c_f - 1)/4 over what i revealed or said".format(
        config.COST.LAMBDA))
    ok(turns_ok, "agent samples: every turn but the settlement, with its agent's R_i")


if __name__ == "__main__":
    main()
