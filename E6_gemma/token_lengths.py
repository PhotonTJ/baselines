"""token_lengths.py - how long E6's prompts really are, in Gemma 3 tokens. Text only: needs the
`tokenizers` package and a Gemma 3 tokenizer.json already on disk; no torch, no model.

    python token_lengths.py <tokenizer.json> [episodes.jsonl]

Two states per scenario, train and test: the end of a real episode if episodes.jsonl has one,
and a worst case (every private fact revealed, 12 lines of history, every field and two actions
per needed fact in the notes, in the facts' full words). Prints the percentiles and how many prompts would pass the config limits."""
import json
import sys

from tokenizers import Tokenizer

import config
import env
import notes
import prompts

TEMPLATE = 20       # chat-template tokens around system + user


def main(tok_path, ep_path=None):
    tok = Tokenizer.from_file(tok_path)
    n = lambda s: len(tok.encode(s, add_special_tokens=False).ids)
    stu, tea = prompts.PROFILES["student"], prompts.PROFILES["teacher"]
    got = {k: [] for k in ("route", "notes_student", "notes_teacher", "turn", "settle")}

    def measure(sc, transcript, revealed):
        bud = {a: 3 for a in sc.agent_ids}
        nt = notes.Notes(sc.settlement_schema["decisions"])
        need = sorted(set(sc.decisive_fact_ids()) & revealed) or sorted(revealed)
        text = lambda f: sc.private_facts[f]["text"]            # noqa: E731
        if need:
            nt, _ = notes.merge(nt, notes.check_update({
                "fields": {k: {"value": text(need[i % len(need)]), "from": need[i % len(need)]}
                           for i, k in enumerate(nt.keys)},
                "actions": [{"target": "the person named", "detail": text(f), "from": f}
                            for f in need for _ in range(2)], "ask": "why " * 30}), revealed)
        nt, new = nt.render(), (need or [None])[0]
        got["route"].append(stu.route_prompt(sc, nt, transcript, revealed, bud, 5, 3))
        got["notes_student"].append(stu.notes_prompt(sc, nt, transcript, revealed, new))
        got["notes_teacher"].append(tea.notes_prompt(sc, nt, transcript, revealed, new))
        for a in sc.agent_ids:
            dm = a == sc.decision_maker
            got["turn"].append(prompts.build_agent_prompt(
                sc, a, nt, transcript, revealed,
                ["free", "reveal"] + (["settle"] if dm else []), 5, 3))
            if dm:
                got["settle"].append(prompts.build_agent_prompt(
                    sc, a, nt, transcript, revealed, ["settle"], 12, 1))

    train = env.load_scenarios(config.DATA.TRAIN_PATH)
    test = env.load_scenarios(config.DATA.TEST_PATH)
    for sc in train + test:
        facts = list(sc.private_facts)
        lines = ["{} (reveal {}): {}".format(sc.fact_owner(f), f, sc.private_facts[f]["text"])
                 for f in facts]
        measure(sc, (lines + lines)[:12], set(facts))
    if ep_path:
        by_uid = {s.uid: s for s in test}
        for line in open(ep_path, encoding="utf-8"):
            ep = json.loads(line)
            if ep["uid"] in by_uid:
                tr = ep["transcript"][:-1]
                rev = {w.split(")")[0] for t in tr for w in t.split("(reveal ")[1:2]}
                measure(by_uid[ep["uid"]], tr, rev)

    sys_len = {k: n(prompts.SYS_AGENT if k in ("turn", "settle") else prompts.SYS_ROUTER)
               for k in got}
    A, R = config.AGENT, config.ROUTER
    short = min(R.MAX_SEQ_LEN, R.MAX_TRAIN_LEN)
    limit = {"route": (8, R.MAX_SEQ_LEN), "notes_student": (R.NOTES_MAX_TOKENS, short),
             "notes_teacher": (R.NOTES_MAX_TOKENS, short),
             "turn": (A.AGENT_MAX_TOKENS, A.MAX_SEQ_LEN),
             "settle": (A.SETTLE_MAX_TOKENS, A.MAX_SEQ_LEN)}
    over = 0
    print("{:<16s} {:>6s} {:>6s} {:>6s} {:>6s} {:>7s} {:>6s}  over".format(
        "prompt", "n", "p50", "p99", "max", "+output", "limit"))
    for k, ps in got.items():
        ls = sorted(len(e.ids) + sys_len[k] + TEMPLATE
                    for e in tok.encode_batch(ps, add_special_tokens=False))
        out, lim = limit[k]
        bad = sum(1 for x in ls if x + out > lim)
        over += bad
        print("{:<16s} {:>6d} {:>6d} {:>6d} {:>6d} {:>7d} {:>6d}  {} ({:.1%})".format(
            k, len(ls), ls[len(ls) // 2], ls[int(len(ls) * .99)], ls[-1], ls[-1] + out, lim,
            bad, bad / len(ls)))
    print("OK: nothing is cut or dropped" if not over else
          "WARNING: prompts over the limit are cut in sampling or dropped from training")
    return over


if __name__ == "__main__":
    sys.exit(1 if main(*sys.argv[1:]) else 0)
