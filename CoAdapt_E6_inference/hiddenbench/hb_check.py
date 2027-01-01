"""hb_check.py - checks without a model: the converted data, the grading, what each reader sees,
and whole meetings with scripted agents.   python hiddenbench/hb_check.py"""

from __future__ import annotations

import collections
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import env
import hb_data
import hb_eval
import prompts

FAILS = []
NUM = {"two": 2, "three": 3, "four": 4, "five": 5}


def ok(cond, msg):
    print("  [{}] {}".format("ok" if cond else "FAIL", msg))
    if not cond:
        FAILS.append(msg)


class Script:
    """Router and participants in one: ask every participant once, reveal, then settle."""

    class cfg:
        NOTES_MAX_TOKENS = AGENT_MAX_TOKENS = SETTLE_MAX_TOKENS = 1

    def __init__(self, scens, answers, right=True, oom_above=0):
        self.scens, self.answers, self.right = scens, answers, right
        self.oom_above, self.votes = oom_above, 0

    def find(self, u):
        s = [s for s in self.scens if s.description in u
             and prompts.fmt_shared(s.shared_context) in u]
        assert len(s) == 1, "{} scenarios match a prompt".format(len(s))
        return s[0]

    def choose_batch(self, users, options):
        out = []
        for u, o in zip(users, options):
            s = self.find(u)
            left = [f for f, v in s.private_facts.items() if v["owner"] != s.decision_maker
                    and "  {} (revealed by".format(f) not in u]
            out.append(s.fact_owner(left[0]) if left else s.decision_maker)
        return out

    def write_batch(self, users, n, temperature=None):
        return [('{"fields": {}, "actions": [], "ask": ""}', [1]) for _ in users]

    def generate_batch(self, users, system, n, who="agent", temperature=None):
        if self.oom_above and len(users) > self.oom_above:
            raise env._OOM("scripted")
        out = []
        for u in users:
            s = self.find(u)
            options, correct = self.answers[s.uid]
            say = correct if self.right else next(o for o in options if o != correct)
            if u.startswith("[TASK]"):
                self.votes += 1
                raw = json.dumps({"answer": say})
            elif "[WRITE THE SETTLEMENT NOW]" in u:
                assert who == "dm"
                raw = json.dumps({"action": "settle", "settlement": {
                    "decisions": {"answer": say}, "commitments": [],
                    "justification_fact_ids": list(s.private_facts), "credited_facts": []}})
            elif "reveal is available for: " in u:
                f = u.split("reveal is available for: ")[1].split("\n")[0].split(", ")[0]
                raw = json.dumps({"action": "reveal", "fact_id": f, "content": "x"})
            else:
                raw = '{"action": "settle"}'
            out.append((u, raw))
        return out

    def release(self):
        pass


def main():
    raw = {hb_data.UID0 + r["id"]: r for r in hb_data.load_raw()}
    with open(hb_data.OUT, encoding="utf-8") as f:
        rows = {r["uid"]: r for r in json.load(f)}
    scens = env.load_scenarios(hb_data.OUT)
    answers = hb_data.load_answers()

    print("\n1. DATA")
    ok(len(scens) == 65 and {s.uid for s in scens} == set(raw), "65 scenarios, none dropped")
    ok(all(rows[u] == json.loads(json.dumps(hb_data.convert(r))) for u, r in raw.items()),
       "the file is what hb_data.py writes")
    words = lambda t: collections.Counter(re.findall(r"\S+", t))            # noqa: E731
    ok(all(words(r["description"]) == words(rows[u]["description"])
           + words(" ".join(rows[u]["deleted"])) for u, r in raw.items()),
       "task texts: nothing changed or added; study mechanics deleted in {} scenarios".format(
           sum(bool(r["deleted"]) for r in rows.values())))
    bad = []
    for s in scens:
        for n in re.findall(r"\b(two|three|four|five) other (?:participants|community leaders)",
                            s.description, re.I):
            if NUM[n.lower()] + 1 != len(s.agents):
                bad.append(s.scenario_id)
    ok(not bad, "group size agrees with every 'N other participants' in the texts {}".format(
        bad or ""))
    ok(all([s.fact_owner(f) for f in s.private_facts] == s.agent_ids for s in scens),
       "one hidden fact per participant, the decision-maker included; {} agents".format(
           dict(collections.Counter(len(s.agents) for s in scens))))
    text = json.dumps(list(raw.values())).lower()
    ok(not any(n.lower() in text for n in hb_data.NAMES), "no agent name occurs in the benchmark")

    print("\n2. GRADING")
    for s in scens:
        for e in list(s.content_checks.values()) + list(s.provenance_checks.values()):
            env._compiled(e)
    ok(all(s.required_fact_ids() == {f for f, v in s.private_facts.items()
                                     if v["owner"] != s.decision_maker}
           and s.check_field == {"C1": "answer"}
           and s.deciding["C1"] == set(s.private_facts) for s in scens),
       "E6's rules: required = the others' hidden facts; C1 reads the field 'answer'")
    n = wrong = 0
    for s in scens:
        options, correct = answers[s.uid]
        norms = [hb_data.norm(o) for o in options]
        wrong += any(a != b and " {} ".format(a) in " {} ".format(b) for a in norms for b in norms)
        said = [(x, o) for o in options for name in hb_data.names_of(o, options)
                for x in (name, name.lower(), name.upper(), name + ".",
                          "We choose " + name + " for safety")]
        said += [("", None), (" or ".join(options), None), ("undecided", None)]
        for x, o in said:
            c = env.grade_batch([(s, {"decisions": {"answer": x}, "x": 1}, set())])[0][0]["C1"]
            n += 1
            if hb_data.pick(x, options) != o or c != (o == correct):
                wrong += 1
                print("       ", s.scenario_id, repr(x), hb_data.pick(x, options), o, c)
    ok(not wrong, "{} answers (options, short names, case, sentences, several at once): pick() "
       "and check C1 both right".format(n))

    print("\n3. WHO SEES WHAT")
    leak = own = extra = 0
    for s in scens:
        bud = {a: 3 for a in s.agent_ids}
        stu = prompts.PROFILES["student"]
        router = (stu.route_prompt(s, "", [], set(), bud, 2, 11)
                  + stu.notes_prompt(s, "", [], set(), None))
        leak += sum(v["text"] in router for v in s.private_facts.values())
        for a in s.agent_ids:
            p = prompts.build_agent_prompt(s, a, "", [], set(), ["free", "reveal"], 2, 11)
            own += [f for f, v in s.private_facts.items() if v["text"] in p] != s.owned_facts(a)
            extra += any(x in p for x in ("your stake", "[YOUR PERSONALITY]", "[YOUR TRAITS]"))
    ok(leak == 0, "the router sees no hidden fact")
    ok(own == 0 and extra == 0, "each participant sees its own fact only, and no invented persona")

    print("\n4. MEETINGS WITH SCRIPTED AGENTS")
    plain = env.run_batch
    env.run_batch = hb_eval.with_votes(plain, answers)
    m = Script(scens, answers)
    out = env.run_batch(scens, m, m, None, 1)
    ok(all(o["summary"]["success"] == 1 and o["episode"]["hb"]["answer"] == answers[s.uid][1]
           for s, o in zip(scens, out)), "right answer, all facts revealed and cited: success")
    ok(all(o["summary"]["turns_used"] == len(s.agents) + 1 and o["summary"]["cost_paid"] == 0
           for s, o in zip(scens, out)), "one turn per fact, then the settlement; disclosure is free")
    n_votes = 3 * sum(len(s.agents) for s in scens)
    ok(m.votes == n_votes and all(set(v) == {o["episode"]["hb"]["correct"]} for o in out
                                  for v in o["episode"]["hb"]["votes"].values()),
       "3 votes per participant ({})".format(n_votes))
    s, ep = scens[0], out[0]["episode"]
    vp = hb_eval.vote_prompts(s, answers[s.uid][0], ep)
    facts = [v["text"] for v in s.private_facts.values()]
    ok([[sum(f in p for f in facts) for p in vp[k]] for k in ("pre", "post", "full")]
       == [[1] * 4, [4] * 4, [4] * 4] and "(settle)" in ep["transcript"][-1]
       and not any("(settle)" in p for p in vp["post"]) and "[THE DISCUSSION]" not in vp["pre"][0],
       "votes: before = own fact, after = the record without the settlement, full = every fact")
    m = Script(scens, answers, right=False)
    out = env.run_batch(scens, m, m, None, 1)
    ok(not any(o["summary"]["success"] or o["summary"]["content_passed"] for o in out)
       and all(o["summary"]["prov_passed"] == len(s.agents) for s, o in zip(scens, out)),
       "wrong answer: C1 fails, the citation checks still pass")
    m = Script(scens[:16], answers, oom_above=5)
    out = env.run_batch(scens[:16], m, m, None, 1)
    ok(len(out) == 16 and m.votes == 3 * sum(len(s.agents) for s in scens[:16]),
       "out of memory: the batch is halved and nobody votes twice")
    env.run_batch = plain

    print("\n" + ("ALL CHECKS PASSED" if not FAILS else "{} FAILED".format(len(FAILS))))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
