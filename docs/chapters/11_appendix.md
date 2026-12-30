# A. The shared prompts, on a real scenario

Produced by the code for train scenario `{{uid}}`. Personas, facts and checks are the dataset's.

{{prompts}}

# B. The prompts each baseline adds

Texts written for this project are shown in full, on the same scenario. Texts adapted from a paper's
own prompts are described, with the file that holds them and the list of edits.

{{added_prompts}}

| text | file | origin |
|---|---|---|
| EPO strategist and judge prompts | `epo/prompts.py`, part 2 | the paper's Tables 9 and 10, names adapted |
| Sotopia-ToM arms, coach, belief state | `sotopia_tom/paper.py`, `sotopia_tom/tom_prompts.py` | the paper's Figures 10–15, 23, 24, with 40 edits listed in `sotopia_tom/README.md` §7 |
| SOTOPIA-Ω rating, simple strategy, style sentence | `sotopia_omega/paper_prompts/`, `sotopia_omega/omega_prompts.py` | the authors' files, with the edits in `omega_prompts.EDITS` |
| Sotopia-RL relationship judge, attribution prompt | `sotopia_rl/rl_prompts.py` | written from the paper's description |

# C. Every setting

Generated from each step's own command-line parser, so it matches the code. Settings shared by
several steps of a baseline are listed once, under the first step that has them.

{{settings}}

# D. The self-test checks

Every check of every baseline, as printed by its `selftest.py`.

{{tests}}

# E. Files

{{files}}
