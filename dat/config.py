"""Every setting of the DAT baseline, in one place, with where its value comes from.

Each step script builds its command line from the groups below, so `--help` on any step
lists exactly the settings that step uses, and every run writes the values it ran with to
its own config.json.

"paper" in a help text means DAT's own value (Li et al., arXiv 2406.11978); "released code"
means github.com/likenneth/dialogue_action_token. "D1".."D12" are the decisions of PLAN.md.
The user chose the ALTERNATIVE column for D6, D7 and D9 and the plan's default for the
others; the defaults below are those choices, and the other column is a switch.
"""
import argparse
import os

import meeting

HERE = os.path.dirname(os.path.abspath(__file__))

STEP1, STEP2, STEP3, STEP4 = ("step1_selfclone", "step2_rl", "step3_validate",
                              "step4_evaluate")
LLM = "Qwen/Qwen3-8B"
SPLITS = ["test", "test_seen", "test_unseen", "valid", "train", "all"]


def _run(ap):
    g = ap.add_argument_group("run")
    g.add_argument("--run_name", default="",
                   help="folder name under runs/<step>/ (default: see each step). Re-using "
                        "the name of an unfinished run resumes it.")
    g.add_argument("--seed", type=int, default=1,
                   help="decision D12: one seed, rows compared scenario by scenario")
    g.add_argument("--limit", type=int, default=0,
                   help="use only the first N scenarios (0 = all)")
    g.add_argument("--workers", type=int, default=0,
                   help="meetings played at once. 0 = 128 with vLLM, 32 with transformers "
                        "(their replies are generated in batches; GEN_BATCH sets the "
                        "largest, default 32) and 1 otherwise. Does not change the seeds.")


def _model(ap):
    g = ap.add_argument_group("the model (Qwen3-8B, every baseline's; never trained)")
    g.add_argument("--llm", default=LLM,
                   help="a Hugging Face id or folder; 'mock' = the scripted stand-in (tests); "
                        "'tiny' = a small random model (tests of the PyTorch code). Steps "
                        "2-4: '' = the model the planner was fitted on. paper: "
                        "Llama-2-7B-chat")
    g.add_argument("--llm_dtype", default="bfloat16")
    g.add_argument("--llm_device_map", default="one",
                   help="one = the whole model on the first visible GPU")


def _meeting(ap):
    d = meeting.MeetingConfig()
    g = ap.add_argument_group("meeting (the protocol shared by all baselines)")
    g.add_argument("--temperature", type=float, default=d.temperature,
                   help="sampling of every participant, and of the steered chair unless "
                        "its own temperature is set")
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


def _clone(ap):
    g = ap.add_argument_group("stage 1: the planner and its self-clone (step 1)")
    g.add_argument("--steer", default="chair", choices=["chair", "all"],
                   help="who gets a prefix. chair (D1; the paper steers one agent). all: "
                        "every participant, one planner - not comparable with the baselines "
                        "that change only the chair")
    g.add_argument("--plain_settlement", action="store_true",
                   help="leave the settlement unsteered. Off (D3): every turn of the chair "
                        "is steered, as in the paper")
    g.add_argument("--upmap", default="pca", choices=["pca", "selfclone"],
                   help="the matrix W from an action to the prefix. pca (chosen, D7; paper "
                        "App. A, the released code's default): the first --action_dim "
                        "principal components of the token embeddings, fixed. selfclone "
                        "(the paper's main text): a linear map fitted with the planner")
    g.add_argument("--action_dim", type=int, default=64, help="paper: 64")
    g.add_argument("--n_prefix", type=int, default=2, help="paper: 2 prefix embeddings")
    g.add_argument("--planner_hidden", type=int, default=4096,
                   help="width of the planner's hidden layers (D4; released code: 4096)")
    g.add_argument("--corpus_episodes", type=int, default=1,
                   help="unsteered episodes per train scenario (D5)")
    g.add_argument("--clone_lr", type=float, default=1e-3, help="released code: 1e-3")
    g.add_argument("--clone_epochs", type=int, default=10,
                   help="released code: 10 (its README command: 100). The epoch with the "
                        "lowest held-out NLL is kept")
    g.add_argument("--clone_batch", type=int, default=16,
                   help="released code: 1 x 16 accumulation steps, linear decay")
    g.add_argument("--clone_max_grad_norm", type=float, default=0.0, help="0 = no clipping")
    g.add_argument("--val_size", type=float, default=0.1,
                   help="share of the train SCENARIOS held out for the NLL")
    g.add_argument("--no_grad_checkpointing", action="store_true",
                   help="faster stage 1 if the GPU has room")


def _buffer(ap):
    g = ap.add_argument_group("stage 2a: the buffer (step 2)")
    g.add_argument("--buffer_episodes", type=int, default=2880,
                   help="chosen (D6): 2,880 = 4 per train scenario. paper: 10000")
    g.add_argument("--explore_sigma", type=float, default=0.25,
                   help="deviation, per dimension, of the noise added to the self-cloned "
                        "action. paper: N(0, 0.25); read here as the deviation")
    g.add_argument("--collect_temperature", type=float, default=0.0,
                   help="the steered chair's while collecting. paper: 0")
    g.add_argument("--reward", default="pass_rate", choices=["pass_rate", "shaped"],
                   help="pass_rate (D2): one reward at the end, the verifier's pass rate "
                        "(the paper's form). shaped: plus, for every chair action, the share "
                        "of the needed facts revealed before its next one")


def _rl(ap):
    g = ap.add_argument_group("stage 2b: TD3+BC on the buffer (step 2, D8)")
    g.add_argument("--alpha", type=float, default=2.5,
                   help="weight of Q against the BC term (TD3+BC: 2.5). 0 = no BC term (the "
                        "released code's default)")
    g.add_argument("--gamma", type=float, default=0.99)
    g.add_argument("--tau", type=float, default=0.005)
    g.add_argument("--policy_noise", type=float, default=0.2, help="times --max_delta")
    g.add_argument("--noise_clip", type=float, default=0.5, help="times --max_delta")
    g.add_argument("--policy_freq", type=int, default=2)
    g.add_argument("--batch_size", type=int, default=1024, help="released code: 1024")
    g.add_argument("--critic_lr", type=float, default=1e-5, help="released code: 1e-5")
    g.add_argument("--actor_lr", type=float, default=1e-6, help="released code: 1e-6")
    g.add_argument("--rl_steps", type=int, default=750, help="critic steps; released code: 750")
    g.add_argument("--max_delta", type=float, default=1.0,
                   help="the RL head moves each action dimension by at most this (TD3's "
                        "action range, [-1, 1], put on the residual)")
    g.add_argument("--save_every", type=int, default=150,
                   help="a checkpoint every N critic steps; step 3 plays all of them (D9)")
    g.add_argument("--critic_check", type=float, default=0.1,
                   help="share of the train scenarios kept out of a separate, throw-away "
                        "training run that only tests whether the critic predicts unseen "
                        "meetings (0 = skip). The real run uses the whole buffer")


def _play(ap):
    g = ap.add_argument_group("playing the rows")
    g.add_argument("--chair_temperature", type=float, default=-1.0,
                   help="the chair's, in every row incl. unsteered. -1 (D10): sampled like "
                        "everyone else. 0: greedy")


def _probe(ap):
    ap.add_argument("--probe_meetings", type=int, default=10,
                    help="valid meetings played before and after the training of this step, "
                         "saved to conversations.json (0 = none)")


GROUPS = {"model": _model, "meeting": _meeting, "clone": _clone, "buffer": _buffer,
          "rl": _rl, "play": _play, "probe": _probe}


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


def planner_llm(args, planner):
    """The model a step that starts from a planner runs on."""
    return args.llm or planner.meta["llm"]
