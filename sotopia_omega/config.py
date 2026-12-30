"""Every setting of the SOTOPIA-Omega baseline, in one place, with where its value comes
from.

Each step script builds its command line from the groups below, so `--help` on any step
lists exactly the settings that step uses, and every run writes the values it ran with to
its own config.json.

"paper" in a help text means the value is SOTOPIA-Omega's own (Zhang et al., ACL 2025,
arXiv 2502.15538); "released code" means github.com/WYRipple/SOTOPIA-Omega where the two
differ. "chosen" marks a value this project picked. "O1".."O15" are the decisions of
PLAN.md; for O1-O14 the user chose the plan's ALTERNATIVE column, so that is the default
here and the plan's original default is the switch.
"""
import argparse
import os

import localmodel
import meeting
import strategy
import training

HERE = os.path.dirname(os.path.abspath(__file__))

STEP1, STEP2, STEP3, STEP4 = ("step1_generate", "step2_train", "step3_validate",
                              "step4_evaluate")
SPLITS = ["test", "test_seen", "test_unseen", "valid", "train", "all"]
EXPERT = "Qwen/Qwen3.5-9B"


def _run(ap):
    g = ap.add_argument_group("run")
    g.add_argument("--run_name", default="",
                   help="folder name under runs/<step>/ (default: see the step). Reusing "
                        "the name of an unfinished run resumes it.")
    g.add_argument("--seed", type=int, default=1,
                   help="chosen (O15): one seed; rows are compared scenario by scenario "
                        "with compare.py")
    g.add_argument("--limit", type=int, default=0,
                   help="use only the first N scenarios (0 = all). For a quick trial run.")
    g.add_argument("--workers", type=int, default=0,
                   help="meetings played at once. 0 = 128 with vLLM, 32 with transformers "
                        "(their replies are generated in batches; GEN_BATCH sets the "
                        "largest, default 32) and 1 otherwise. Does not change the seeds.")


def _model(ap):
    g = ap.add_argument_group("the student's base model")
    g.add_argument("--llm", default="Qwen/Qwen3-8B",
                   help="a Hugging Face id or local folder. 'mock' (scripted) and 'tiny' "
                        "(a small random model, step 2 only) are for smoke tests. "
                        "'api:<model>' (LLM_API_BASE, LLM_API_KEY) can be evaluated "
                        "untrained but not trained.")
    g.add_argument("--llm_dtype", default="bfloat16")
    g.add_argument("--llm_device_map", default="one",
                   help="one = the whole model on the first visible GPU")


def _meeting(ap, sampling=True):
    g = ap.add_argument_group("meeting (the protocol shared by all baselines)")
    d = meeting.MeetingConfig()
    if sampling:
        g.add_argument("--temperature", type=float, default=d.temperature,
                       help="sampling of every participant that is NOT the student (and "
                            "of the student with --student_temperature -1)")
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


def _expert(ap):
    g = ap.add_argument_group("the expert (plays every participant while data is generated)")
    g.add_argument("--expert_llm", default=EXPERT,
                   help="chosen (O2): a local Qwen3.5-9B, no API. Needs transformers 5.6 or "
                        "newer. paper: Qwen2.5-72B, much larger than its student. The "
                        "student's own base model here gives the plan's original default.")
    g.add_argument("--expert_temperature", type=float, default=1.0,
                   help="chosen (O13) = released code: 1.0. The shared meeting setting "
                        "is 0.8.")
    g.add_argument("--expert_top_p", type=float, default=0.95, help="released code: 0.95")
    g.add_argument("--expert_top_k", type=int, default=0,
                   help="released code: no top-k (0). Sent to local models only; the "
                        "shared meeting setting is 20.")
    g.add_argument("--side_temperature", type=float, default=-1,
                   help="temperature of the rating and of the hidden thinking calls. "
                        "-1: the expert's own (released code: 1.0 for everything)")


def _method(ap):
    g = ap.add_argument_group("the method (strategy injection)")
    g.add_argument("--who", default="all", choices=["all", "chair"],
                   help="all (chosen, O1; paper): every participant is injected while "
                        "data is generated, every participant's turns are training "
                        "examples, and the student plays every participant at test time. "
                        "chair: all three for the chair only - the setting comparable "
                        "with PPDPP and EPO.")
    g.add_argument("--rate_from", default="round1", choices=["round1", "opening"],
                   help="round1 (chosen, O4; paper's warm-up): nothing is injected until "
                        "every participant has had one turn. opening: from the first "
                        "action.")
    g.add_argument("--signal", default="exact", choices=["exact", "rating"],
                   help="what picks the strategy in a dsi meeting. exact (chosen, O3): "
                        "the share of the facts the decision needs that are on the "
                        "record, no model call (rating.py). rating: the paper's step "
                        "rating by the expert.")
    g.add_argument("--inject_settlement", action="store_true",
                   help="also rate and inject the chair's settlement turn (default, O6: "
                        "the settlement is always the plain prompt)")
    g.add_argument("--nsi_calls", type=int, default=1, choices=[1, 3],
                   help="hidden thinking calls before an NSI action. 1 (chosen, O5): the "
                        "three thinking steps in one call. 3: one call per step, as the "
                        "paper has one prompt per step.")
    g.add_argument("--nsi_max_tokens", type=int, default=384,
                   help="chosen: room for three steps of at most 60 words (a third of it "
                        "per call with --nsi_calls 3)")
    g.add_argument("--goal_c", type=float, default=7.5, help="paper: 7.5")
    g.add_argument("--goal_c_high", type=float, default=8.5, help="paper: 8.5")
    g.add_argument("--goal_p", type=float, default=8.5, help="paper: 8.5")
    g.add_argument("--rating_samples", type=int, default=3,
                   help="replies averaged per rating. released code: 3; paper: 5")
    g.add_argument("--rating_max_tokens", type=int, default=512,
                   help="chosen: two analyses of at most 80 words and two scores")


def _filter(ap):
    g = ap.add_argument_group("the regeneration loop and the filter")
    g.add_argument("--max_attempts", type=int, default=4, help="paper: 4")
    g.add_argument("--filter", default="rating", choices=["rating", "verifier"],
                   help="rating (chosen, O7; paper): the expert rates the finished "
                        "meeting and its goal_c must reach the bar. verifier: every check "
                        "of the scenario must pass (uses the answer key).")
    g.add_argument("--accept_with_nsi", type=float, default=8.0,
                   help="paper: 8.0 when NSI was used in the meeting (released code: 8.5)")
    g.add_argument("--accept_without_nsi", type=float, default=8.5,
                   help="paper: 8.5 otherwise (released code: 8.0)")
    g.add_argument("--keep", default="passing", choices=["passing", "best"],
                   help="passing (chosen, O8): always play --max_attempts meetings and "
                        "keep every one that passes (the best one if none does). best "
                        "(paper): stop at the first that passes; keep one per scenario.")
    g.add_argument("--corpus_actions", default="spoken", choices=["spoken", "all"],
                   help="spoken (chosen, O9): spoken turns are training examples, the "
                        "chair's settlement is not. all (paper): every action.")


def _student(ap):
    g = ap.add_argument_group("how the student plays")
    g.add_argument("--student_temperature", type=float, default=0.0,
                   help="0 (chosen, O13): greedy. -1: sampled like the rest of the "
                        "meeting (--temperature, --top_p, --top_k). The untrained row "
                        "uses the same setting, so the two rows differ only in weights.")
    g.add_argument("--sdiv", default="auto", choices=["auto", "minilm", "bow", "off"],
                   help="S_div, the paper's action-diversity score (O14; sdiv.py)")
    g.add_argument("--sdiv_alpha", type=float, default=10, help="paper: 10")


GROUPS = {"model": _model, "meeting": _meeting, "expert": _expert, "method": _method,
          "filter": _filter, "student": _student,
          "training": lambda ap: training.add_args(
              ap.add_argument_group("training (LoRA fine-tuning)"))}


def parser(description, groups, sampling=True):
    ap = argparse.ArgumentParser(description=description,
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    _run(ap)
    for name in groups:
        if name == "meeting":
            _meeting(ap, sampling)
        else:
            GROUPS[name](ap)
    return ap


def defaults():
    """Every setting at its default."""
    ap = parser("", list(GROUPS))
    ap.add_argument("--corpus", default="dsi", choices=list(strategy.MODES))
    return ap.parse_args([])


def parse(ap, argv=None):
    """A step that does not show a group still carries its settings, at their defaults."""
    args = ap.parse_args(argv)
    for name, value in vars(defaults()).items():
        if not hasattr(args, name):
            setattr(args, name, value)
    return args


def meeting_config(args, expert=False):
    """expert=True: the meeting as the expert plays it (its own sampling)."""
    return meeting.MeetingConfig(
        temperature=args.expert_temperature if expert else args.temperature,
        top_p=args.expert_top_p if expert else args.top_p,
        top_k=args.expert_top_k if expert else args.top_k,
        advisor_max_tokens=args.advisor_max_tokens,
        chair_max_tokens=args.chair_max_tokens,
        settle_max_tokens=args.settle_max_tokens,
        max_reveals_per_turn=args.max_reveals_per_turn,
        settle_outside_cap=args.settle_outside_cap)


def as_dict(args):
    return {k: v for k, v in sorted(vars(args).items())}


def workers(args, run, *models):
    """How many meetings to play at once (--workers)."""
    n = localmodel.workers(args.workers, *models)
    if n > 1:
        run.log("%d meetings at a time" % n)
    return n
