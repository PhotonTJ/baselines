"""Every setting of the EPO baseline, in one place, with where its value comes from.

Each step script builds its command line from the groups below, so `--help` on any step
lists exactly the settings that step uses, and every run writes the values it ran with to
its own config.json.

"paper" / "authors' code" in a help text means the value is EPO's own (Liu et al. 2025;
github.com/AlibabaResearch/DAMO-ConvAI/tree/main/EPO). "chosen" marks a value this
project picked, with the reason.
"""
import argparse
import os

import localmodel
import meeting

HERE = os.path.dirname(os.path.abspath(__file__))

STEP1, STEP2, STEP3, STEP4 = "step1_collect", "step2_rewards", "step3_train", "step4_evaluate"


def _common(ap):
    g = ap.add_argument_group("run")
    g.add_argument("--run_name", default="",
                   help="folder name under runs/<step>/ (default: a timestamp). Reusing "
                        "the name of an unfinished run resumes it.")
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--limit", type=int, default=0,
                   help="use only the first N scenarios (0 = all). For a quick trial run.")


def _llm(ap):
    g = ap.add_argument_group("dialogue model LLM_d (frozen: plays the chair and the "
                              "other participants)")
    g.add_argument("--llm", default="Qwen/Qwen3-8B",
                   help="a Hugging Face id or local folder; 'api:<model>' for an "
                        "OpenAI-compatible server (LLM_API_BASE, LLM_API_KEY); 'mock' "
                        "for the scripted test model")
    g.add_argument("--llm_dtype", default="bfloat16")
    g.add_argument("--llm_device_map", default="one",
                   help="one = the whole model on the first visible GPU")
    g.add_argument("--workers", type=int, default=0,
                   help="meetings played at once. 0 = 128 with vLLM, 32 with transformers "
                        "(their replies are generated in batches; GEN_BATCH sets the "
                        "largest, default 32) and 1 otherwise. Does not change the seeds.")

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


def _strategist(ap):
    g = ap.add_argument_group("strategist LLM_s (the model EPO trains)")
    g.add_argument("--strategist", default="Qwen/Qwen3-8B",
                   help="base model: a Hugging Face id or local folder. 'tiny' (a small "
                        "random model) and 'mock' (scripted) are for smoke tests only. "
                        "For collecting round 1 it may also be another "
                        "local model, e.g. Qwen/Qwen3.5-9B.")
    g.add_argument("--strategist_dtype", default="bfloat16")
    g.add_argument("--strategist_device_map", default="one",
                   help="one = the whole model on the first visible GPU")
    g.add_argument("--strategy_temperature", type=float, default=0.7,
                   help="paper: 0.7, in training and at test time")
    g.add_argument("--strategy_max_tokens", type=int, default=48,
                   help="chosen: room for the 10 words the prompt asks for, and some")
    g.add_argument("--no_settle_strategy", action="store_true",
                   help="give a strategy only when the chair speaks, not when it records "
                        "the decision (default: at every chair turn, as the paper has a "
                        "strategy at every turn of its agent)")
    g.add_argument("--tuning", default="lora", choices=["lora", "full"],
                   help="chosen: lora. The authors fine-tune all weights ('full'), which "
                        "for an 8B model needs float32 weights, gradients and optimiser "
                        "state: well over 100 GB of GPU memory.")
    g.add_argument("--lora_r", type=int, default=16)
    g.add_argument("--lora_alpha", type=int, default=32)
    g.add_argument("--lora_dropout", type=float, default=0.05)


def parser(description, llm=True, strategist=True):
    ap = argparse.ArgumentParser(description=description,
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    _common(ap)
    if llm:
        _llm(ap)
    if strategist:
        _strategist(ap)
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


def workers(args, llm, strategist, run):
    """How many meetings to play at once (--workers)."""
    n = localmodel.workers(args.workers, llm, strategist)
    if n > 1:
        run.log("%d meetings at a time" % n)
    return n
