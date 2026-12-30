"""Every hyperparameter of the PPDPP baseline, in one place, with where its value comes from.

Each step script builds its command line from the groups below, so `--help` on any step
lists exactly the settings that step uses, and every run writes the values it ran with to
its own config.json.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:                 # so `python ppdpp/step1_...py` works from anywhere
    sys.path.insert(0, ROOT)

from common import meeting  # noqa: E402


def _common(ap):
    g = ap.add_argument_group("run")
    g.add_argument("--run_name", default="",
                   help="folder name under runs/<step>/ (default: a timestamp). Reusing "
                        "the name of an unfinished run resumes it.")
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--limit", type=int, default=0,
                   help="use only the first N scenarios of each split (0 = all). For a "
                        "quick trial run.")
    g.add_argument("--workers", type=int, default=0,
                   help="meetings played at once. 0 = 128 with vLLM, 32 with transformers "
                        "(their replies are generated in batches; GEN_BATCH sets the "
                        "largest, default 32) and 1 otherwise. Does not change the seeds.")

    g = ap.add_argument_group("language model (plays the chair, the advisors, the critic)")
    g.add_argument("--llm", default="Qwen/Qwen3-8B",
                   help="a Hugging Face id or local folder; 'api:<model>' for an "
                        "OpenAI-compatible server (LLM_API_BASE, LLM_API_KEY); 'mock' "
                        "for the scripted test model")
    g.add_argument("--llm_dtype", default="bfloat16")
    g.add_argument("--llm_device_map", default="one",
                   help="one = the whole model on the first visible GPU")

    g = ap.add_argument_group("meeting (shared by all baselines; see common/meeting.py)")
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


def _planner(ap):
    g = ap.add_argument_group("planner (PPDPP: a RoBERTa classifier over the acts)")
    g.add_argument("--planner", default="roberta-large",
                   help="Hugging Face id or local folder. 'tiny' = a small random "
                        "RoBERTa and 'stub' = a table, both for smoke tests only.")
    g.add_argument("--max_seq_length", type=int, default=512, help="PPDPP: 512")
    g.add_argument("--dropout", type=float, default=0.5, help="PPDPP: 0.5")


def _critic(ap):
    g = ap.add_argument_group("critic (PPDPP's reward)")
    g.add_argument("--critic_samples", type=int, default=10, help="PPDPP: 10")
    g.add_argument("--critic_temperature", type=float, default=1.1, help="PPDPP: 1.1")
    g.add_argument("--critic_max_tokens", type=int, default=24)


def parser(description, planner=False, critic=False):
    ap = argparse.ArgumentParser(description=description,
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    _common(ap)
    if planner:
        _planner(ap)
    if critic:
        _critic(ap)
    return ap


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
