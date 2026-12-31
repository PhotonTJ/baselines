"""hb_eval.py - one arm, one seed on HiddenBench. hb_run.py calls it.

    python hiddenbench/hb_eval.py <baseline|trained|last> <seed> [adapter folder]

This is E6's evaluate.py, unchanged, pointed at hiddenbench_ood.json: the same meeting, prompts,
temperatures, grading, crash recovery and files. Output: runs/<NAME>/hiddenbench/seed<N>/.

One thing is added to every episode (key "hb" in <arm>_episodes.jsonl): the benchmark's own
measurement. HiddenBench scores what each participant would answer by itself:

    pre    before the meeting: the shared information and its own fact
    post   after the meeting: the same, plus the public record, the notes and the dialogue
    full   with every hidden fact in hand, no meeting: the ceiling

These votes are asked after the meeting is over and change nothing in it. They are written by the
participants' adapter (none in the baseline).
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import config
import env
import hb_data
import prompts
import resume

VOTE_MAX_TOKENS = 64
VOTE = """[TASK] {desc}

[INFORMATION EVERY PARTICIPANT HAS]
{shared}

[INFORMATION {who}]
{facts}
{record}
[OPTIONS]
{options}

[YOUR ANSWER]
Which option is correct? Answer for yourself, from the information above only.

[OUTPUT FORMAT] - one JSON object, nothing else:
{{"answer": "<one option, copied exactly>"}}"""

RECORD = """
[FORMALLY REVEALED FACTS] (the public record of the meeting)
{revealed}

[MEETING NOTES]
{notes}

[THE DISCUSSION]
{history}
"""


def out_dir(seed):
    return config.path("hiddenbench", "seed{}".format(seed))


def vote_prompts(scen, options, episode):
    """{"pre" | "post" | "full": [one prompt per participant]}"""
    facts = lambda fs: "\n".join("  " + scen.private_facts[f]["text"] for f in fs)  # noqa: E731
    dialogue = list(episode["transcript"])
    if dialogue and dialogue[-1].startswith("{} (settle)".format(scen.decision_maker)):
        dialogue.pop()                  # the settlement is the answer, not part of the talk
    record = RECORD.format(revealed=prompts.fmt_revealed(scen, set(episode["revealed"])),
                           notes=episode["final_notes"],
                           history=prompts.fmt_history(dialogue, None))

    def ask(own, who, rec=""):
        return VOTE.format(desc=scen.description, shared=prompts.fmt_shared(scen.shared_context),
                           who=who, facts=facts(own), record=rec,
                           options="\n".join("  - " + o for o in options))

    ids, mine = scen.agent_ids, "ONLY YOU WERE GIVEN"
    return {"pre": [ask(scen.owned_facts(a), mine) for a in ids],
            "post": [ask(scen.owned_facts(a), mine, record) for a in ids],
            "full": [ask(list(scen.private_facts), "GIVEN TO YOU IN ADDITION") for _ in ids]}


def read_vote(raw, options):
    obj = env.extract_json(raw)
    return hb_data.pick(obj.get("answer", "") if obj else raw, options)


def with_votes(run_batch, answers):
    """env.run_batch, with the votes and the decision-maker's answer added to every episode."""
    def run(scens, router, agent, *a, **k):
        outs = run_batch(scens, router, agent, *a, **k)
        # run_batch calls itself when it splits a batch: those parts already have their votes.
        todo = [(s, o["episode"]) for s, o in zip(scens, outs) if "hb" not in o["episode"]]
        users, slots = [], []
        for s, ep in todo:
            options, correct = answers[s.uid]
            dec = (ep["settlement"] or {}).get("decisions")
            said = env._text(dec.get(hb_data.FIELD)) if isinstance(dec, dict) else ""
            ep["hb"] = {"options": options, "correct": correct, "settled_answer": said,
                        "answer": hb_data.pick(said, options), "votes": {}, "votes_raw": {}}
            for kind, ps in vote_prompts(s, options, ep).items():
                users += ps
                slots += [(ep["hb"], kind)] * len(ps)
        raws = env._in_chunks(
            lambda u: agent.generate_batch(u, prompts.SYS_AGENT, VOTE_MAX_TOKENS, who="agent"),
            users, config.HW.SETTLE_BATCH, lambda: env._empty_cache(router, agent))
        for (hb, kind), (_, raw) in zip(slots, raws):
            hb["votes"].setdefault(kind, []).append(read_vote(raw, hb["options"]))
            hb["votes_raw"].setdefault(kind, []).append(raw.strip())
        return outs
    return run


def main(arm, seed, adapters=None):
    config.DATA.TEST_PATH = hb_data.OUT
    config.EVAL_DIR = out_dir(seed)
    config.RUN.SEED = seed
    env.run_batch = with_votes(env.run_batch, hb_data.load_answers())
    import evaluate                     # after the settings; imports torch
    if adapters and arm != config.EVAL.BASELINE:
        missing = [k for k in ("router", "agent", "dm")
                   if not os.path.isdir(os.path.join(adapters, k))]
        if missing:
            print("[FATAL] {} has no {} folder".format(adapters, "/".join(missing)))
            sys.exit(resume.EXIT_FATAL)
        info = resume.read_json(os.path.join(adapters, "state.json")) or {}
        evaluate.find_adapters = lambda _arm: (adapters, info)
    evaluate.main(arm)


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        print(__doc__)
        sys.exit(resume.EXIT_FATAL)
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3] if len(sys.argv) == 4 else None)
