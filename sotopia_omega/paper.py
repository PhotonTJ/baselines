"""The authors' prompts, exactly as released (github.com/WYRipple/SOTOPIA-Omega).

paper_prompts/ holds their files unchanged: the nine prompt files of `prompt/` and the
prompt constants of dynamic_dialog_generate.py (lines 15-61). Nothing here is edited; what
this baseline sends is built from these texts in omega_prompts.py, edit by edit.
"""
import os
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(HERE, "paper_prompts")


def _load(filename):
    scope = {}
    with open(os.path.join(FOLDER, filename), encoding="utf-8") as f:
        source = f.read()
    with warnings.catch_warnings():         # the authors' files are kept byte for byte,
        warnings.simplefilter("ignore")     # including an escape Python now warns about
        exec(compile(source, filename, "exec"), scope)
    return scope


_gen = _load("generator_prompts.py")

# the step rating (paper C.2.1; prompt/prompt_step_score.py)
STEP_SCORE = _load("prompt_step_score.py")["prompt_step_score"]

# Native Strategy Clone: the plain prompt's head and tail
HEAD = _gen["HEAD_PROMPT"]
PLAIN_TAIL = _gen["SHORT_TAIL_PROMPT"]

# Simple Strategy Injection: the same tail with one extra sentence
SSI_TAIL = _gen["SHORT_TAIL_PROMPT_W_EASY_STRATEGY"]
SSI_SENTENCE = SSI_TAIL.split("\n")[1]

# Negotiation Strategy Injection: the slow workflow, one file per sub-step
NSI = {name: _load(name + ".py")[name] for name in (
    "neg_1_1_init_utility", "neg_1_2_resource_assessment_have_case",
    "neg_2_1_guess_other_utility", "neg_2_2_assessment_difference_have_case",
    "neg_3_1_proposed_draft", "neg_3_2_update_utility_together",
    "neg_3_3_give_proposed", "neg_3_4_confirm_proposal")}

# the draft is rewritten into the character's voice before it is said
CHANGE_STYLE = _load("neg_0_change_style.py")["neg_0_change_style"]
STYLE_SENTENCE = CHANGE_STYLE.strip().split("\n")[0]

# values of the released generator and of the paper, for config.py and the README
CODE = {"max_turn": 20, "max_attempts": 4, "rating_samples": 3, "warmup_turns": 6,
        "temperature": 1.0, "top_p": 0.95, "max_tokens": 8192,
        "expert": "Qwen2.5-72B-Instruct"}
PAPER = {"rating_samples": 5, "goal_c": 7.5, "goal_p": 8.5,
         "accept_with_nsi": 8.0, "accept_without_nsi": 8.5,
         "lora_r": 8, "lora_alpha": 16, "lr": 5e-5, "epochs": 3, "batch_size": 32,
         "cutoff_len": 4096, "val_size": 0.1, "s_div_alpha": 10}
