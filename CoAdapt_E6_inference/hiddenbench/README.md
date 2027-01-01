# HiddenBench as the out-of-distribution test of E6 (Qwen3-4B + Qwen3-8B)

65 hidden-profile tasks ([paper](https://arxiv.org/abs/2505.11556),
[data](https://huggingface.co/datasets/YuxuanLi1225/HiddenBench)). Nothing is trained on them. No file
of E6 is changed; everything is in this folder.

```bash
python hiddenbench/hb_check.py                   # no GPU, a few seconds
python hiddenbench/hb_run.py                     # baseline + trained, seeds 42 43 44, report
python hiddenbench/hb_run.py --ckpt <folder>     # adapters from a folder with router/ agent/ dm/
```

The trained adapters are not in the repository (GitHub refuses files over 100 MB). Unpack
`CoAdapt_E6_inference.zip` over this folder, so that `runs/E6/ckpt/best/` has `router/`, `agent/` and
`dm/`. Install as in [../README.md](../README.md); `data/test.json` does not need replacing. The same
command resumes after a crash.

## How a task becomes an E6 meeting

| HiddenBench | E6 |
|---|---|
| 3 or 4 participants, one hidden fact each | the same participants and facts; A1 is the decision-maker and holds one too |
| shared information | shared context |
| the options | one decision field, `answer` |
| the correct option | check C1; case and short names ("Site C" for "Site C (Hilltop park)") count |
| - | provenance checks, E6's rule: each fact cited, and revealed if another participant holds it |
| - | no personality, traits, motives, decoys or gradable commitments: left out, not invented |
| - | c_f = 1 for every fact, so disclosure costs nothing |
| payoff ($1/$2) and "you don't know when the chat ends" | deleted, in 8 tasks; the rest of the text is word for word |

Models, prompts, 12 turns, routing, notes, temperatures and one settlement per meeting are as in E6's test.

## What to report

Output: `runs/E6/hiddenbench/` (`report.log`, `results.json`, `per_scenario.csv`, and per seed the
full conversations in `<arm>_episodes.jsonl`).

- **accuracy**: the decision-maker's settled answer is the correct option. The main number.
- **votes** before / after / with all facts: what each participant answers by itself. These are the
  benchmark's own measures (Y_pre, Y_post, Y_full; mean over participants). They are asked after the
  meeting and do not influence it. The question's wording is ours, and the meeting is E6's (12 turns, a
  router, a decision-maker), so numbers from the paper are a reference, not a like-for-like comparison.
- **E6 success** also demands that every fact is revealed and cited; HiddenBench does not ask for that.
- The five published human studies are listed apart: a model may know their answers.

Differences from E6's data that the models never saw in training: 3-4 participants instead of 5-7, one
fact each instead of 2-3, one decision instead of 3-5. With 65 tasks the confidence intervals are wide.
