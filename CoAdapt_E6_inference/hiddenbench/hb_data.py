"""hb_data.py - HiddenBench (65 hidden-profile tasks, arXiv 2505.11556) in E6's scenario schema.

    python hiddenbench/hb_data.py        writes hiddenbench/hiddenbench_ood.json (no torch)

    HiddenBench                    E6
    hidden_information[i]      ->  private fact PF{i+1}, owned by A{i+1}: one fact each, as in the
                                   benchmark. A1 is the decision-maker and holds PF1 (in E6's data
                                   the decision-maker holds facts of its own too)
    shared_information[i]      ->  shared context S{i+1}
    possible_answers           ->  the one decision field, "answer"
    correct_answer             ->  content check C1
    (no counterpart)           ->  provenance checks: each hidden fact is cited, and revealed if
                                   it is not the decision-maker's own (E6's rule)

What HiddenBench does not have is left out, not invented: personalities, traits, motives, decoys,
commitments. c_f is 1 for every fact, i.e. disclosure costs nothing. Roles are all "Participant":
the benchmark's participants are symmetric, and a role would tell the router who knows what.

The task texts are the benchmark's own words. Only the study's mechanics are deleted: the $1/$2
payoff and the "you don't know when the chat ends" lines (MECHANICS below). main() prints every
deleted sentence.
"""

from __future__ import annotations

import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "hiddenbench_raw.json")    # huggingface.co/datasets/YuxuanLi1225/HiddenBench
OUT = os.path.join(HERE, "hiddenbench_ood.json")

FIELD = "answer"
UID0 = 10000                    # uid = UID0 + the benchmark's id, apart from E6's 0..1099
NAMES = ["Avery", "Blair", "Casey", "Devon"]        # none occurs in a benchmark text (hb_check.py)
ROLE = "Participant"
# Published human studies: a model may know their answers, so the report lists them apart.
LITERATURE = {"toma_butera_2009", "baker_2010", "schulz_hardt_mojzisch_2012",
              "graetz_et_al_1998", "Stasser_Stewart_1992"}

# A sentence is deleted only if it matches one of these. Real constraints that mention money or
# minutes ("cannot survive transport longer than 45 minutes", "should cost $7 million or less")
# must stay: they decide the answer.
MECHANICS = re.compile(
    r"\bearn (?:an additional )?\$\d|maximize your rewards|\bchat will\b|"
    r"when the discussion will end|how much time you have left", re.I)


# ============================================================
# ANSWERS
# ============================================================

def norm(x):
    x = str(x).lower().replace("\u2019", "'").replace("'", "")
    return " ".join(re.sub(r"[^a-z0-9]+", " ", x).split())


def names_of(option, options):
    """The option and the short names that identify it: 'Site C (Hilltop park)' is also 'Site C'
    or 'Hilltop park'; 'Option A: X' is also 'Option A' or 'X'."""
    out = [option]
    for rx in (r"^(.+?)\s*\((.+)\)$", r"^(.+?):\s*(.+)$"):
        m = re.match(rx, option)
        out += list(m.groups()) if m else []
    out += [re.sub(r"^the\s+", "", x, flags=re.I) for x in out]
    out += [x.rstrip(".") for x in out]
    others = [" {} ".format(norm(o)) for o in options if o != option]
    keep = [x for x in dict.fromkeys(out)
            if x == option or (len(norm(x)) > 2 and not any(
                " {} ".format(norm(x)) in o for o in others))]
    return keep


def pick(value, options):
    """The one option `value` names, or None (no option, or more than one)."""
    v = " {} ".format(norm(value))
    hit = [o for o in options if any(" {} ".format(norm(n)) in v for n in names_of(o, options))]
    return hit[0] if len(hit) == 1 else None


def content_check(answer, options):
    """The same rule as pick(), in the check language of env.py (which has no .lower())."""
    def forms(o):
        out = []
        for n in names_of(o, options):
            for x in (n, n.replace("\u2019", "'"), n.replace("'", "\u2019")):
                out += [x, x.lower(), x.upper(), x.title()]
        return list(dict.fromkeys(out))
    good = forms(answer)
    bad = [f for o in options if o != answer for f in forms(o) if not any(f in g for g in good)]
    return ("any(any(w in v for w in {!r}) and not any(w in v for w in {!r}) "
            "for v in [decisions.get({!r}, '')])".format(good, bad, FIELD))


# ============================================================
# CONVERSION
# ============================================================

def clean(text):
    """(the task text without the study's mechanics, [deleted sentences])."""
    kept, gone = [], []
    for line in text.split("\n"):
        parts = re.split(r"(?<=[.!?])\s+", line.strip())
        good = [s for s in parts if not MECHANICS.search(s)]
        gone += [s for s in parts if MECHANICS.search(s)]
        if good or not parts:
            kept.append(" ".join(good))
    out = "\n".join(kept).strip()
    # The lead-in of the deleted payoff list.
    m = re.search(r"\s*After the discussion:\s*$", out)
    if m:
        gone.append(m.group(0).strip())
        out = out[:m.start()]
    return out, gone


def convert(rec):
    hidden, options = rec["hidden_information"], rec["possible_answers"]
    ids = ["A{}".format(k + 1) for k in range(len(hidden))]
    dm = ids[0]
    desc, gone = clean(rec["description"])
    facts = {"PF{}".format(k + 1): {"owner": ids[k], "text": t, "c_f": 1}
             for k, t in enumerate(hidden)}
    shared = {"S{}".format(k + 1): t for k, t in enumerate(rec["shared_information"])}
    prov = {}
    for k, (f, v) in enumerate(facts.items()):
        cited = "{!r} in justification_fact_ids".format(f)
        prov["P{}".format(k + 1)] = (cited if v["owner"] == dm else
                                     "{!r} in revealed and {}".format(f, cited))
    return {
        "uid": UID0 + rec["id"], "scenario_id": rec["name"], "domain":
            "literature" if rec["name"] in LITERATURE else "hiddenbench",
        "eval_group": "unseen", "scenario_type": "hidden_profile", "num_agents": len(ids),
        "description": desc,
        "agents": [{"agent_id": a, "name": NAMES[k], "role": ROLE} for k, a in enumerate(ids)],
        "decision_maker": dm, "shared_context": shared, "private_facts": facts,
        "views": {a: list(shared) + ["PF{}".format(k + 1)] for k, a in enumerate(ids)},
        "interaction_config": {"turn_order": ids, "turn_cap": 12},
        # E6's schema, so the settlement has the shape the models were trained to write.
        "settlement_schema": {
            "decisions": {FIELD: "one of: " + " | ".join(options)},
            "credited_facts": ["fact_id"],
            "commitments": [{"type": "string", "target": "string", "detail": "string"}],
            "justification_fact_ids": ["fact_id"], "revealed": ["fact_id"]},
        "acceptance_conditions": ["The answer must be {}.".format(rec["correct_answer"])],
        "content_checks": {"C1": content_check(rec["correct_answer"], options)},
        "provenance_checks": prov,
        "decisive_facts": [{"fact_id": f, "owner": v["owner"], "flips": ["C1", p]}
                           for (f, v), p in zip(facts.items(), prov)],
        "decoy_facts": [],
        "options": options, "correct_answer": rec["correct_answer"], "deleted": gone,
    }


def load_raw():
    with open(RAW, encoding="utf-8-sig") as f:
        return json.load(f)


def load_answers():
    """{uid: (options, correct answer)}; env.Scenario does not keep these two."""
    with open(OUT, encoding="utf-8") as f:
        return {r["uid"]: (r["options"], r["correct_answer"]) for r in json.load(f)}


def main():
    rows = [convert(r) for r in load_raw()]
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump(rows, f, indent=1, ensure_ascii=False)
    print("{} scenarios -> {}".format(len(rows), OUT))
    print("deleted sentences (study mechanics), with the number of scenarios:")
    count = {}
    for r in rows:
        for s in r["deleted"]:
            count[s] = count.get(s, 0) + 1
    for s, n in count.items():
        print("  {}x  {}".format(n, s.encode("ascii", "replace").decode()))


if __name__ == "__main__":
    main()
