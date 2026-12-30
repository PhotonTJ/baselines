# EPO on the new CSA dataset

[EPO](https://arxiv.org/abs/2502.12486) (Liu et al., ACL 2025): a trained language model,
the **strategist**, reads the meeting from the decision-maker's (the chair's) point of view
and writes a short free-text strategy before each of the chair's turns. A frozen dialogue
model plays the chair and is told the strategy as a suggestion. After the meeting an LLM
judge names the strategies that were critical, and the strategist is trained to make
rewarded strategies more likely.

This folder is self-contained. It has its own copy of the dataset, the split, the meeting
rules, the verifier and the metrics, and imports nothing from outside `epo/`. `PLAN.md` is
the plan it was built from.

## Run it

All commands are run from this folder (`new_baselines/epo/`).

```bash
pip install -r requirements.txt
```

**0. Check the machine (no GPU, no downloads):**

```bash
python selftest.py
```

```bash
python smoke_test.py
```

The first runs 21 checks on the data, the meeting, the prompts and the reward arithmetic.
The second runs all four steps and a second round on a few scenarios with a scripted
dialogue model. **Run the smoke test on the training machine before a real run.** It is the
only thing that exercises the strategist's PyTorch code, which could not be run on the
Windows laptop this was written on.

**1. Collect** (720 train scenarios × 4 = 2880 meetings, the untrained strategist advising
the chair):

```bash
python step1_collect.py --llm Qwen/Qwen3-8B --strategist Qwen/Qwen3-8B --rollouts 4 --strategy_temperature 0.7 --temperature 0.8 --top_p 0.95 --top_k 20 --seed 1
```

**2. Judge and weight** (the judge names the critical strategies of every meeting; each
strategy gets its training weight, positive if its meeting did better than the other
meetings of the same scenario, negative if worse):

```bash
python step2_rewards.py --prm Qwen/Qwen3-8B --prm_temperature 0.7 --gamma 0.99 --judge_reward score --advantage_baseline scenario --advantage_norm dataset --seed 1
```

**3. Train the strategist** (reward-weighted likelihood, LoRA; one strategist per learning
rate, the one with the best pass rate on the valid scenarios is kept):

```bash
python step3_train.py --llm Qwen/Qwen3-8B --strategist Qwen/Qwen3-8B --tuning lora --lora_r 16 --lora_alpha 32 --lr 1e-5 1e-4 --epochs 3 --batch_size 32 --warmup_ratio 0.03 --scheduler cosine --cutoff_len 4096 --negative_nll_cap 8.0 --valid_meetings 45 --seed 1
```

**4. The full test set** (335 meetings = 135 seen + 200 unseen):

```bash
python step4_evaluate.py --llm Qwen/Qwen3-8B --policy rl --split test --strategy_temperature 0.7 --seed 1
```

Every value shown is the default, so `python stepN_....py` alone does the same thing. Each
step finds the previous step's newest finished run by itself.

Useful variations:

| what | how |
|---|---|
| a quick trial on a few scenarios | add `--limit 20` to any step |
| the untrained strategist (report this next to EPO) | step 4 with `--policy base` |
| the no-strategist control | step 4 with `--policy none` |
| the whole dataset (1100) instead of the test set | step 4 with `--split all` |
| more or fewer meetings at once | `--workers N` (default 32 with a local model) |
| a local model folder | `--llm /path/to/model --strategist /path/to/model` |
| resume a run that died | rerun the same command with the same `--run_name` |
| a second round (EPO's iterative self-play) | steps 1–3 again, step 1 with `--round 2` |
| the authors' exact weighting rule | step 2 with `--judge_reward one --advantage_baseline none --advantage_norm trajectory` |
| one meeting per scenario (`--rollouts 1`) | step 2 with `--advantage_baseline dataset`; the default needs two or more meetings of a scenario to compare |
| one learning rate, no comparison | step 3 with `--lr 1e-5` |
| more learning rates | step 3 with `--lr 1e-5 3e-5 1e-4`; each adds a training run and 45 valid meetings |
| the authors' full fine-tuning | step 3 with `--tuning full --lr 1e-6` (see "Memory") |
| a strategy only when the chair speaks, not when it settles | `--no_settle_strategy` on steps 1, 3 and 4 |
| out of GPU memory in step 3 | add `--grad_checkpointing`, or `--valid_meetings 0` |

Step 1 is the long one: 2880 meetings is roughly 31,000 model calls. They are generated in
batches (32 meetings at once; environment variable `GEN_BATCH`). `--rollouts 2` halves it.
Models are read from `MODELS_DIR` (default `/workspace/models`), where `python
download_models.py` in the folder above puts them.

**Memory.** With LoRA and `--strategist` equal to `--llm`, the adapters are attached to the
dialogue model's own weights and switched off whenever it speaks as a participant, so one
copy of the model is loaded. Full fine-tuning keeps float32 weights, gradients and
optimiser state for all 8B parameters, which is well over 100 GB.

## What every run saves

`runs/<step>/<run_name>/` (run name = a timestamp unless `--run_name` is given):

| file | what is in it |
|---|---|
| `config.json` | every setting, the command line, the dataset's name and sha256, the split's hash |
| `log.txt` | everything printed |
| `results.json` | the numbers for that step, and a `warnings` list when something looks wrong |
| `conversations.json` | every meeting, turn by turn (details below) |
| `*.png` | the plots listed below |

Each turn in `conversations.json` records who spoke, the text, the raw model output, the
facts put on the record, and the strategy the chair was given. Each meeting also records
the settlement, every check's pass/fail, each fact's kind (decisive / supporting /
distractor), every malformed model output, and under `epo` the strategist's own
conversation with its raw replies.

Step-specific files:

| step | extra files |
|---|---|
| 1 | `score_distribution.png`, `strategy_lengths.png` |
| 2 | `conversations.json` (every judged meeting again, with the judge's reply and each strategy's reward, return, baseline and weight under `epo.judge`, and the weight on each strategy), `rl_data.json` (the training set, in the authors' format, with rewards, returns, baselines, weights, and the weights the authors' rule would give), `prm_verdicts.json` (the judge's raw reply per meeting), `advantages.png`, `critical_by_turn.png`, `weight_by_score.png` |
| 3 | `strategist/` (the chosen checkpoint), `candidates/lr_<value>/` (one checkpoint per learning rate), `train_log.json` (one row per optimiser step and learning rate), `valid_conversations.json` (valid meetings before training and after each candidate), `loss.png`, `nll.png` (strategies pushed up and pushed down, per learning rate), `lr.png`, `valid_before_after.png` |
| 4 | `paper_table.txt` (the row for the table, also tab-separated), `strategies.json` (every strategy written, for quoting), `by_domain.png`, `by_participants.png` |

## How it works here

- **The meeting** is the protocol every baseline uses: the dataset's speaking order, at
  most `turn_cap` utterances with the settlement inside, explicit reveals. The chair opens,
  every other participant speaks, the chair may speak once more (620 of 1100 scenarios),
  then the chair records the decision.
- **The strategist** writes one strategy at every chair turn, the settlement turn included:
  2 strategies per meeting in 480 scenarios, 3 in 620. It sees what the chair sees, and
  nothing else.
- **The chair** gets one added sentence: "A strategy for this turn proposed by an expert
  is: …. If you think the strategy is useful and helpful, you can generate your reply by
  referring to it." It may ignore it.
- **The judge** (PRM) reads the finished meeting, the strategies and the meeting's score,
  and returns the indexes of the critical strategies.
- **Reward:** the meeting's score (share of checks passed, 0 to 1) for every strategy the
  judge named, and for the last strategy whether named or not; 0 otherwise. The judge
  decides which strategies get the credit, the outcome decides how much there is.
- **Weight:** returns discounted with γ = 0.99, minus the average return of the same
  scenario's four meetings at the same strategy position, divided by the largest absolute
  value in the whole set. A meeting that did better than its siblings gets positive
  weights, a worse one negative weights.
- **Training:** each strategy is made more likely (positive weight) or less likely
  (negative weight) in proportion to its weight, 3 passes over the fixed set of meetings.
  A strategy with a negative weight stops being pushed down once its loss passes
  `--negative_nll_cap`, so the loss cannot run away.
- **Learning rate:** step 3 trains one strategist per value of `--lr` from the same
  starting point, plays the 45 valid scenarios with each, drops any that broke the
  strategist (wrong format, empty or repeated strategies), and keeps the best pass rate.
- **Scoring:** `verifier.py` evaluates the dataset's own check expressions. The training
  score comes from train scenarios only.

## Is this EPO?

| component | EPO paper / released code | here |
|---|---|---|
| action space | a free-text strategy, `Strategy: …`, within 10 words | same |
| strategist prompt | paper Table 9 (SOTOPIA) | same sentences, names adapted |
| strategist's conversation | context → strategy → new turns → strategy … | same |
| strategy hand-off | the sentence in the authors' `generate.py` | same sentence |
| process reward | an LLM judge returns the critical strategy indexes (Table 10) | same prompt and output format |
| reward rule, γ | the authors' `preprocessing.py`: named → 1, last → score, γ 0.99 | named → score, last → score, γ 0.99 (deviation 2) |
| weights | return ÷ largest return of the meeting, never negative | return − scenario average, ÷ largest of the set (deviation 2) |
| loss | the authors' `reward_weighted_loss` | same quantity |
| warm start | none | none |
| schedule | 3 epochs, batch 32, cosine, 3% warm-up, final checkpoint | same |
| strategist sampling | temperature 0.7, in training and at test time | same |
| who gets strategies | both parties of a two-party dialogue | the chair only |
| models | Llama3-8B strategist, GPT-4o dialogue model and judge | `Qwen/Qwen3-8B` for all three |
| per-dataset parts | strategist prompt, judge prompt, score | the names in both prompts; score = share of checks passed |

**Deviations, each switchable:**

1. **LoRA, learning rate chosen on valid from 1e-5 and 1e-4** (`--tuning full --lr 1e-6`
   is the authors' setting). The authors' rate is for full fine-tuning and does not carry
   over to adapters, so step 3 compares candidates instead of trusting one guess.
2. **The weighting rule** differs from the authors' in three ways, each with its own
   switch: a named strategy earns the meeting's score instead of 1 (`--judge_reward`), the
   scenario's average return is subtracted (`--advantage_baseline`), and weights are
   scaled over the whole set instead of inside each meeting (`--advantage_norm`).
   `--judge_reward one --advantage_baseline none --advantage_norm trajectory` is the
   authors' rule exactly; `selftest.py` checks it against their code. Reasons are in the
   findings below. Report this deviation in the paper.
3. **4 meetings per train scenario**, 2880 in all, about 270 optimiser steps. The paper
   has about 459 steps on its own data.
4. **Round-1 strategies are written by the untrained strategist.** In the paper they are
   written by GPT-4-Turbo. `--strategist Qwen/Qwen3.5-9B` on step 1 uses another local model for it.
5. **The chair only.** The other participants are the environment, identical for every
   baseline.
6. **One round by default.** `--round 2` adds a round of collecting with the trained
   strategist and continuing its training.
7. **Each strategy is scored in its own forward pass** instead of one pass over the whole
   trajectory. Same loss; see the findings.

## What was found

**About EPO on this task**

Three problems with the authors' weighting rule on meetings this short, and what the
defaults do about each. Step 2 computes the weights under both rules for the same judged
meetings and reports how a meeting's total weight relates to its score
(`weights_vs_score` in `results.json`, `weight_by_score.png`), so the difference can be
quoted from a real run.

- **A meeting's outcome hardly mattered. Fixed by `--advantage_norm dataset`.** The
  authors normalise inside each meeting. With 2–3 strategies per meeting, a meeting that
  passed 20% of its checks and one that passed 90% get the same weights (`[0.99, 1.00]`)
  unless the judge separates them. `selftest.py` shows this case.
- **The judge outweighed the outcome. Fixed by `--judge_reward score`.** Under the
  authors' rule a named strategy gets reward 1 even in a meeting that scored 0, and the
  last strategy of a perfect meeting gets at most 1. Now a named strategy earns the
  meeting's score, so a failed meeting rewards nothing whatever the judge names. The judge
  still decides which strategies get credit inside a meeting, and with a local 8B judge
  those picks remain the weakest part: step 2 warns when the judge names everything, names
  nothing, or cannot be read.
- **Weights were never negative. Fixed by `--advantage_baseline scenario`.** The authors'
  rule only ever pushes the strategist towards what it already wrote. Subtracting the
  average return of the same scenario's meetings makes the worse meetings' strategies less
  likely, and removes how hard the scenario is from the signal. This is REINFORCE with a
  baseline. It needs two or more meetings per scenario; step 2 stops with an explanation
  when there is only one.

What these fixes do not settle:

- **Negative weights can damage a language model.** Pushing a sentence's likelihood down
  has no floor. Two guards: `--negative_nll_cap` stops pushing a strategy down once its
  loss passes 8, and step 3 rejects a candidate whose strategies lose their format, come
  out empty, or collapse into repeats. `nll.png` shows both curves. Neither guard has been
  run with a real model.
- **The learning rate is chosen on 45 valid meetings, one sampled run each.** A few points
  of pass rate between candidates is noise; step 3 says so in its warnings. Treat the
  choice as "not broken" more than "best".
- **Four meetings is a small sample for a baseline.** With 4 rollouts a scenario's average
  is noisy, and where all four score the same every weight is 0. Step 2 reports the share
  of meetings with zero weight.

**About the paper and its code**

- **The paper says "on-policy REINFORCE"; the released code trains offline** on a fixed
  file of collected trajectories with a weighted likelihood loss. This folder follows the
  code.
- **The released reward has a term the paper does not mention:** the final score on the
  last strategy.
- **The return formula printed in the paper is wrong;** the code uses the ordinary
  discounted return. `selftest.py` checks this folder against the code on 2000 cases.
- **Round-1 data in the paper comes from a stronger model** (GPT-4-Turbo), so part of its
  reported gain is learning from that model's strategies.
- **Full fine-tuning is in the config, not in the paper,** and needs float32 weights: an
  update at lr 1e-6 is below bfloat16's resolution and would be rounded away. The
  estimate of 70 GB in `PLAN.md` was too low.

**About the implementation**

- **Qwen3's chat template formats the turn being generated differently from past turns**
  (an empty `<think>` block). Scoring a whole trajectory in one pass, as the authors do
  with Llama-3, would train on a format the strategist never sees when it writes. So each
  strategy is scored on exactly the prompt it was written from. This is from reading the
  template; it has not been run here.
- **Two stale numbers in the shared code were corrected.** `common/meeting.py` and
  `ppdpp/config.py` said one-reveal-per-turn makes 382 scenarios unsolvable. The measured
  figure was 621 on the previous version of the dataset; on this one it is 0.
- **The model wrapper tokenised chat prompts with special tokens added a second time.**
  Harmless for Qwen, a doubled start token for Llama-family models. Fixed here and in
  `common/llm.py`.
- **This folder duplicates the shared environment** by request. `selftest.py` compares the
  two on all 1100 scenarios (split, scores, every prompt, a scripted meeting turn for
  turn) whenever `common/` sits next to `epo/`. A change to the meeting rules has to be
  made in both places.

**Not tested**

- `strategist.py` and the model wrapper in `llm.py` have run on a small random model only (CPU, transformers 5.13, peft 0.22). They have never
  run on a GPU or with Qwen3-8B.
- No real model has been run, so there are no results yet.

## Settings to confirm

These must match the other baselines and the main method, or be changed everywhere:

- **The split:** `data/split.json`, a byte-for-byte copy of the one PPDPP uses.
- **The dialogue model:** `--llm`, default `Qwen/Qwen3-8B` with thinking off.
- **The turn protocol:** the dataset's order with the settlement inside the cap.
- **Reveals per turn:** `--max_reveals_per_turn`, default 1.

EPO's own choices: the judge model (`--prm`), the weighting rule (this folder's fixed
version or the authors'), the learning rates to compare (`--lr`), the number of rounds.

## Layout

```
data/               the 3 dataset files, their sha256, the split
data.py             loader and split
verifier.py         scoring against the dataset's checks
meeting.py          the meeting: turn protocol, participants, reveals, the record
prompts.py          participant prompts; the strategist's and the judge's prompts
episode.py          one meeting with a strategist; running many
strategist.py       the strategist: untrained, trained (LoRA or full), scripted
rewards.py          judge reply -> rewards -> returns -> weights
evaluate.py         playing an evaluation set; the paper-table row
llm.py              local model, OpenAI-compatible server, scripted model
metrics.py  runlog.py  oracle.py  mock_llm.py  config.py
step1_collect.py  step2_rewards.py  step3_train.py  step4_evaluate.py
selftest.py  smoke_test.py
```
