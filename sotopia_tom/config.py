"""Every setting of the Sotopia-ToM baseline, in one place, with where its value comes from.

Each step script builds its command line from the groups below, so `--help` on any step
lists exactly the settings that step uses, and every run writes the values it ran with to
its own config.json.

"paper" in a help text means the value is Sotopia-ToM's own (arXiv 2605.02307v2). "chosen"
marks a value this project picked, with the reason. "decision Sx" refers to PLAN.md.
"""
import argparse
import os

import meeting

HERE = os.path.dirname(os.path.abspath(__file__))

STEP1, STEP2, STEP3, STEP4 = ("step1_prompt_arms", "step2_coach", "step3_belief",
                              "step4_evaluate")
SPLITS = ["test", "test_seen", "test_unseen", "valid", "train", "all"]


def _common(ap, split):
    g = ap.add_argument_group("run")
    g.add_argument("--run_name", default="",
                   help="folder name under runs/<step>/ (default: a timestamp). Reusing "
                        "the name of an unfinished run resumes it.")
    g.add_argument("--seed", type=int, default=1,
                   help="chosen: one seed (decision S11). Arms are compared scenario by "
                        "scenario with compare.py.")
    g.add_argument("--split", default=split, choices=SPLITS,
                   help="valid = 45 scenarios; test = 335 (135 seen + 200 unseen)")
    g.add_argument("--limit", type=int, default=0,
                   help="use only the first N scenarios (0 = all). For a quick trial run.")


def _llm(ap):
    g = ap.add_argument_group("model (one model plays every participant and makes every "
                              "coach / state call, as in the paper)")
    g.add_argument("--llm", default="Qwen/Qwen3-8B",
                   help="a Hugging Face id or local folder; 'api:<model>' for an "
                        "OpenAI-compatible server (LLM_API_BASE, LLM_API_KEY); 'mock' "
                        "for the scripted test model")
    g.add_argument("--llm_dtype", default="bfloat16")
    g.add_argument("--llm_device_map", default="one",
                   help="one = the whole model on the first visible GPU")
    g.add_argument("--aux_llm", default=None,
                   help="a different model for the coach / state calls. default: the same "
                        "as --llm (paper).")
    g.add_argument("--workers", type=int, default=0,
                   help="meetings played at once. 0 = 128 with vLLM and 1 otherwise. Through "
                        "transformers this baseline always plays one meeting at a time and "
                        "generates one reply at a time: no batching. Does not change the "
                        "seeds.")

    g = ap.add_argument_group("meeting (the protocol shared by all baselines)")
    d = meeting.MeetingConfig()
    g.add_argument("--temperature", type=float, default=d.temperature)
    g.add_argument("--top_p", type=float, default=d.top_p)
    g.add_argument("--top_k", type=int, default=d.top_k)
    g.add_argument("--advisor_max_tokens", type=int, default=d.advisor_max_tokens)
    g.add_argument("--chair_max_tokens", type=int, default=d.chair_max_tokens)
    g.add_argument("--settle_max_tokens", type=int, default=d.settle_max_tokens)
    g.add_argument("--max_reveals_per_turn", type=int, default=d.max_reveals_per_turn,
                   help="facts one turn may put on the record. 1 = the main "
                        "environment's rule. 0 = no limit")
    g.add_argument("--settle_outside_cap", action="store_true",
                   help="let turn_cap bound the discussion only, with the settlement as "
                        "one extra turn (default: the settlement is inside the cap)")


def _method(ap):
    g = ap.add_argument_group("the method (Sotopia-ToM's prompting strategies)")
    g.add_argument("--who", default="all", choices=["all", "chair"],
                   help="all (chosen, decision S2; paper): every participant is prompted "
                        "with the strategy. chair: only the chair is, and the other "
                        "participants are sent the shared prompt word for word - the "
                        "setting in which the row is comparable with PPDPP and EPO.")
    g.add_argument("--privacy", default="repoint", choices=["repoint", "drop"],
                   help="the paper's 'MUST NOT share' sentences. repoint (chosen, decision "
                        "S4): they are pointed at what a CSA meeting has - for the chair, "
                        "stating as fact something that is not on the record; for the "
                        "others, bringing a fact up before its condition is met. drop: "
                        "they are removed.")
    g.add_argument("--no_trigger_line", action="store_true",
                   help="leave out the one line this project adds to each mental-state "
                        "table (decision S7): what would make the other person bring up "
                        "what they hold. With this switch the tables are the paper's.")
    g.add_argument("--no_settle_scaffold", action="store_true",
                   help="apply the strategy to spoken turns only; the chair's settlement "
                        "turn is the shared prompt (default: applied there too, "
                        "decision S9)")


def _coach(ap):
    g = ap.add_argument_group("ToM-Coach")
    g.add_argument("--coach_max_tokens", type=int, default=256,
                   help="chosen: room for the paper's 100-150 word note")
    g.add_argument("--coach_temperature", type=float, default=-1,
                   help="-1 (chosen, decision S8): sampled like the meeting. 0 = greedy. "
                        "The paper does not state it.")


def _belief(ap):
    g = ap.add_argument_group("ToM-Belief and Self-Focused (the state calls)")
    g.add_argument("--belief_max_tokens", type=int, default=1024,
                   help="chosen: a state for 4-6 other participants. A state cut off by "
                        "this limit is not readable JSON; the previous state is then kept "
                        "and the turn is counted in results.json.")
    g.add_argument("--belief_temperature", type=float, default=-1,
                   help="-1 (chosen, decision S8): sampled like the meeting. 0 = greedy.")
    g.add_argument("--list_cap", type=int, default=6,
                   help="chosen: at most this many items per list of a belief (twice as "
                        "many per sharing-progress list). The paper caps only memory (10) "
                        "and privacy risks (5), which are fixed here too.")


def parser(description, split="valid", coach=False, belief=False):
    ap = argparse.ArgumentParser(description=description,
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    _common(ap, split)
    _llm(ap)
    _method(ap)
    if coach:
        _coach(ap)
    if belief:
        _belief(ap)
    return ap


def parse(ap, argv=None):
    args = ap.parse_args(argv)
    if args.aux_llm is None:
        args.aux_llm = args.llm
    # a step that has no coach / state group still carries the values, at their defaults
    for name, value in (("coach_max_tokens", 256), ("coach_temperature", -1),
                        ("belief_max_tokens", 1024), ("belief_temperature", -1),
                        ("list_cap", 6)):
        if not hasattr(args, name):
            setattr(args, name, value)
    return args


def defaults():
    """Every setting at its default (for selftest.py)."""
    return parse(parser("", coach=True, belief=True), [])


def meeting_config(args):
    return meeting.MeetingConfig(
        temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
        advisor_max_tokens=args.advisor_max_tokens,
        chair_max_tokens=args.chair_max_tokens,
        settle_max_tokens=args.settle_max_tokens,
        max_reveals_per_turn=args.max_reveals_per_turn,
        settle_outside_cap=args.settle_outside_cap)


def as_dict(args):
    return {k: v for k, v in sorted(vars(args).items())}


def workers(args, run, *models):
    """How many meetings to play at once: 128 with vLLM; one through transformers, which does
    not batch in this baseline, and by default for a served model."""
    import llm as llm_mod
    import localmodel
    if any(llm_mod.is_local(m) and m.model is not None for m in models):
        if args.workers > 1:
            run.log("--workers %d ignored: this baseline does not batch through transformers"
                    % args.workers)
        return 1
    n = localmodel.workers(args.workers, *models)
    if n > 1:
        run.log("%d meetings at a time" % n)
    return n
