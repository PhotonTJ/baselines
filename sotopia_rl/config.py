"""Every setting of the Sotopia-RL baseline, in one place, with where its value comes from.

Each step script builds its command line from the groups below, so `--help` on any step
lists exactly the settings that step uses, and every run writes the values it ran with to
its own config.json.

"paper" in a help text means Sotopia-RL's own value (Yu, Qi et al., arXiv 2508.03905, v3);
"released code" means github.com/sotopia-lab/sotopia-rl where the two differ. "R1".."R15"
are the decisions of PLAN.md. The user chose the ALTERNATIVE column for R1, R2, R3, R6, R7,
R8, R9 and R14, and the plan's default for R4, R5, R10, R11, R12, R13 and R15; the defaults
below are those choices, and the other column is a switch.
"""
import argparse
import os

import localmodel
import meeting

HERE = os.path.dirname(os.path.abspath(__file__))

STEP1, STEP2, STEP3, STEP4 = ("step1_collect", "step2_train", "step3_validate",
                              "step4_evaluate")
SPLITS = ["test", "test_seen", "test_unseen", "valid", "train", "all"]


def _run(ap):
    g = ap.add_argument_group("run")
    g.add_argument("--run_name", default="",
                   help="folder name under runs/<step>/ (default: see each step). Re-using "
                        "the name of an unfinished run resumes it.")
    g.add_argument("--seed", type=int, default=1,
                   help="decision R15: one seed, rows compared scenario by scenario")
    g.add_argument("--limit", type=int, default=0,
                   help="use only the first N scenarios (0 = all)")
    g.add_argument("--workers", type=int, default=0,
                   help="meetings played at once. 0 = 128 with vLLM, 32 with transformers "
                        "(their replies are generated in batches; GEN_BATCH sets the "
                        "largest, default 32) and 1 otherwise. Does not change the seeds.")


def _model(ap):
    g = ap.add_argument_group("the model (Qwen3-8B, every baseline's)")
    g.add_argument("--llm", default="Qwen/Qwen3-8B",
                   help="a Hugging Face id or folder; 'mock' = the scripted stand-in (tests); "
                        "'tiny' = a small random model (smoke test of the PyTorch code). "
                        "paper: Qwen2.5-7B-Instruct")
    g.add_argument("--llm_dtype", default="bfloat16")
    g.add_argument("--llm_device_map", default="one",
                   help="one = the whole model on the first visible GPU")


def _meeting(ap):
    d = meeting.MeetingConfig()
    g = ap.add_argument_group("meeting (the protocol shared by all baselines)")
    g.add_argument("--temperature", type=float, default=d.temperature,
                   help="sampling of every participant the policy does not play, and of "
                        "the episodes of step 1")
    g.add_argument("--top_p", type=float, default=d.top_p)
    g.add_argument("--top_k", type=int, default=d.top_k)
    g.add_argument("--advisor_max_tokens", type=int, default=d.advisor_max_tokens)
    g.add_argument("--chair_max_tokens", type=int, default=d.chair_max_tokens)
    g.add_argument("--settle_max_tokens", type=int, default=d.settle_max_tokens)
    g.add_argument("--max_reveals_per_turn", type=int, default=d.max_reveals_per_turn,
                   help="facts one turn may put on the record. 1 = the main "
                        "environment's rule. 0 = no limit")
    g.add_argument("--settle_outside_cap", action="store_true",
                   help="let the settlement come after turn_cap (off in every baseline)")


def _episodes(ap):
    g = ap.add_argument_group("the episodes and their rewards (step 1)")
    g.add_argument("--episode_llm", default="",
                   help="who plays the episodes. '' = --llm, Qwen3-8B playing itself "
                        "(chosen, R3). paper: a stronger model (GPT-4o); e.g. "
                        "Qwen/Qwen3.5-9B")
    g.add_argument("--episodes_per_scenario", type=int, default=1,
                   help="paper: 1 (R4). More average out the luck of a single meeting")
    g.add_argument("--judge_llm", default="",
                   help="who scores each participant's relationship (R5). '' = the episode "
                        "model. paper: GPT-4o (SOTOPIA's evaluator)")
    g.add_argument("--judge_max_tokens", type=int, default=1024)
    g.add_argument("--judge_temperature", type=float, default=0.0)
    g.add_argument("--attribution", default="computed", choices=["computed", "llm"],
                   help="computed (chosen, R6): credit the actions that put a needed fact "
                        "on the record or asked for it. llm: the paper's direct "
                        "attribution, 0-3 per action and dimension by --attributor_llm")
    g.add_argument("--attributor_llm", default="",
                   help="--attribution llm only. '' = the episode model. paper: GPT-4o")
    g.add_argument("--attribution_max_tokens", type=int, default=512)
    g.add_argument("--label_settlement", action="store_true",
                   help="also give the settlement a reward and make it a GRPO state. Off "
                        "(chosen, R7): the settlement is cloned in BC only. paper: every "
                        "utterance is labelled")


def _training(ap):
    g = ap.add_argument_group("training (step 2): shared")
    g.add_argument("--lora_r", type=int, default=8, help="paper: 8")
    g.add_argument("--lora_alpha", type=int, default=16,
                   help="paper: 16 (released code: 32 for the reward model, 64 for BC)")
    g.add_argument("--lora_dropout", type=float, default=0.05,
                   help="paper: 0.05 (released code: 0.1 for the reward model)")
    g.add_argument("--cutoff_len", type=int, default=4096,
                   help="paper: 4096 tokens; a longer prompt loses its start")
    g.add_argument("--max_grad_norm", type=float, default=1.0)
    g.add_argument("--grad_checkpointing", action="store_true",
                   help="trade speed for memory if training runs out of GPU memory")
    g.add_argument("--val_size", type=float, default=0.1,
                   help="share of the train SCENARIOS held out for BC's and the reward "
                        "model's held-out numbers (whole scenarios, so no meeting is on "
                        "both sides)")
    g.add_argument("--weights", default="1,1,1",
                   help="goal,knowledge,relationship (paper Eq. 4: 1:1:1 is Sotopia-RL; "
                        "1,0,0 is its Goal-RL row)")
    g.add_argument("--probe_meetings", type=int, default=10,
                   help="valid meetings played with the model before training and after "
                        "each stage, saved to conversations.json (0 = none)")
    g = ap.add_argument_group("training: behaviour cloning (R9)")
    g.add_argument("--bc_lr", type=float, default=1e-4, help="paper: 1e-4")
    g.add_argument("--bc_batch_size", type=int, default=2, help="paper: 2")
    g.add_argument("--bc_epochs", type=int, default=3,
                   help="chosen (R9): 3 epochs, the one with the lowest held-out loss "
                        "is kept")
    g.add_argument("--bc_steps", type=int, default=0,
                   help="paper: 500 optimiser steps, the last kept. 0 = use --bc_epochs")
    g.add_argument("--bc_warmup_ratio", type=float, default=0.0,
                   help="not stated in the paper; none in the released trainer")
    g.add_argument("--bc_scheduler", default="linear", choices=["linear", "cosine", "constant"],
                   help="released trainer: the Hugging Face default (linear)")
    g = ap.add_argument_group("training: the reward model (R10, the paper's)")
    g.add_argument("--rm_lr", type=float, default=4e-5,
                   help="paper: 4e-5 (released script: 1e-5)")
    g.add_argument("--rm_batch_size", type=int, default=1,
                   help="paper: 1 (released script: 1 x 8 accumulation x 5 GPUs)")
    g.add_argument("--rm_steps", type=int, default=8000, help="paper: 8,000 training steps")
    g.add_argument("--rm_warmup_ratio", type=float, default=0.1,
                   help="released code: warm-up over 0.1 of the data")
    g.add_argument("--rm_scheduler", default="linear", choices=["linear", "cosine", "constant"],
                   help="released code: the Hugging Face default (linear)")
    g.add_argument("--rm_eval_steps", type=int, default=1000,
                   help="held-out MSE and pair-ranking every N steps; the checkpoint with "
                        "the best held-out pair-ranking accuracy is kept")
    g.add_argument("--rm_gate", type=float, default=0.0,
                   help="stop before GRPO when held-out pair-ranking is below this. 0 = "
                        "never (R13, the paper has no gate); the old build used 0.6")
    g = ap.add_argument_group("training: GRPO (R11, the paper's)")
    g.add_argument("--grpo_lr", type=float, default=5e-6, help="paper: 5e-6")
    g.add_argument("--grpo_batch_states", type=int, default=4, help="paper: batch size 4")
    g.add_argument("--num_generations", type=int, default=16, help="paper: 16")
    g.add_argument("--grpo_epochs", type=int, default=2, help="paper: 2")
    g.add_argument("--beta", type=float, default=0.04,
                   help="KL coefficient. Not stated in the paper; the released script "
                        "leaves TRL's default, 0.04")
    g.add_argument("--grpo_temperature", type=float, default=1.0,
                   help="sampling of the candidates (TRL's default; not stated)")
    g.add_argument("--grpo_top_p", type=float, default=1.0)
    g.add_argument("--grpo_scheduler", default="linear", choices=["linear", "cosine", "constant"],
                   help="TRL's default (linear, no warm-up)")
    g.add_argument("--grpo_max_states", type=int, default=0,
                   help="use at most N training states per epoch (0 = all)")
    g.add_argument("--settle_reward", default="verifier", choices=["verifier", "rm"],
                   help="with --label_settlement: how a settlement candidate is scored. "
                        "verifier (chosen, R8): its checks, exactly. rm: the reward model")
    g.add_argument("--samples_every", type=int, default=1,
                   help="write every Nth step's candidates to grpo_samples.jsonl (1 = all)")


def _student(ap):
    g = ap.add_argument_group("how the policy plays (steps 2-4)")
    g.add_argument("--who", default="all", choices=["all", "chair"],
                   help="all (chosen, R2): the policy speaks for every participant. chair: "
                        "for the chair only, the others are the base model (the row "
                        "comparable with PPDPP, EPO)")
    g.add_argument("--student_temperature", type=float, default=0.0,
                   help="0 (chosen, R14): greedy. -1: sampled like the meeting (0.8)")


GROUPS = {"model": _model, "meeting": _meeting, "episodes": _episodes,
          "training": _training, "student": _student}


def parser(description, groups):
    ap = argparse.ArgumentParser(description=description,
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    _run(ap)
    for name in groups:
        GROUPS[name](ap)
    return ap


def defaults():
    return parser("", list(GROUPS)).parse_args([])


def parse(ap, argv=None):
    """A step that does not show a group still carries its settings, at their defaults."""
    args = ap.parse_args(argv)
    for name, value in vars(defaults()).items():
        if not hasattr(args, name):
            setattr(args, name, value)
    return args


def meeting_config(args):
    return meeting.MeetingConfig(
        temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
        advisor_max_tokens=args.advisor_max_tokens, chair_max_tokens=args.chair_max_tokens,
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
