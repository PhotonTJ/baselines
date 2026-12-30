# 4. EPO

*EPO: Explicit Policy Optimization for Strategic Reasoning in LLMs via Reinforcement Learning*
(Liu et al., ACL 2025, arXiv 2502.12486). Folder: `epo/`. Run from inside it.

## 4.1 The method

Two language models. The **strategist** (trained) reads the meeting from the chair's point of
view and writes one short free-text strategy before each chair turn. The **dialogue model**
(frozen) plays the chair and is told the strategy as a suggestion. After the meeting a judge, the
**process reward model** (PRM), names the strategies that were critical. Rewarded strategies are
then made more likely.

```flow
run: 1 Collect :: 2,880 meetings with the untrained strategist
run: 2 Judge :: which strategies were critical; a weight for each
train: 3 Train :: one strategist per learning rate, best on valid kept
eval: 4 Test :: 335 meetings
```

| part | here |
|---|---|
| strategist | Qwen3-8B with LoRA r 16, α 32; temperature 0.7 |
| dialogue model and judge | Qwen3-8B, frozen |
| strategies per meeting | 2 in 480 scenarios, 3 in 620 (the settlement turn gets one too) |

**How the chair is told** (the authors' sentence, names adapted): *"A strategy for this turn
proposed by an expert is: …, which may help achieve …'s goal smoothly and quickly. If you think
the strategy is useful and helpful, you can generate your reply by referring to it."*

## 4.2 Step 1 — collect meetings

1. Play each of the 720 train scenarios 4 times: 2,880 meetings.
2. Before each chair turn, add one message to the strategist's own conversation. The first holds
   what the chair knows and the meeting so far; later ones hold only the new turns.
3. The strategist replies `Strategy: <at most 10 words>`. The parser strips the tag, cuts anything
   over 40 words, and counts wrong formats, empty strategies and cuts.
4. Append the strategy sentence to the chair's prompt and play the turn. Other participants are
   never told.
5. Save the meeting, and the strategist's conversation under `epo.messages`. That conversation is
   the training example.

```bash
python step1_collect.py --llm Qwen/Qwen3-8B --strategist Qwen/Qwen3-8B --rollouts 4 --strategy_temperature 0.7 --temperature 0.8 --top_p 0.95 --top_k 20 --seed 1
```

**Saves** `conversations.json`, `results.json`, `score_distribution.png`, `strategy_lengths.png`.

**Check:** the share of strategies in the right format, and how varied they are.

## 4.3 Step 2 — judge and weight

1. Give the judge the whole meeting, the numbered strategies and the score on a 0–10 scale. It
   returns `{"indexes": [...], "reasoning": "..."}`.
2. Read the indexes. Drop and count any that are out of range or repeated. A reply cut off
   mid-reasoning still yields its indexes.
3. Compute rewards, returns, baselines and weights (`rewards.py`):

<div class="eq">
reward &nbsp; r<sub>t</sub> = meeting score, if the judge named strategy t or t is the last; else 0<br>
return &nbsp; R<sub>t</sub> = r<sub>t</sub> + 0.99 · R<sub>t+1</sub><br>
baseline &nbsp; b<sub>t</sub> = mean of R<sub>t</sub> over the 4 meetings of the same scenario, same position<br>
weight &nbsp; A<sub>t</sub> = (R<sub>t</sub> − b<sub>t</sub>) / largest |R − b| in the whole set
</div>

4. Write `rl_data.json` in the authors' format, and the weights their own rule would have given.

```bash
python step2_rewards.py --prm Qwen/Qwen3-8B --prm_temperature 0.7 --gamma 0.99 --judge_reward score --advantage_baseline scenario --advantage_norm dataset --seed 1
```

**Worked example.** Four meetings of one scenario, two strategies each, computed with
`rewards.weights` (here these four meetings are the whole set):

| score | judge named | returns | baseline | **weights (default)** | weights (authors' rule) |
|---|---|---|---|---|---|
| 0.80 | 1, 2 | 1.592, 0.800 | 0.796, 0.450 | **+1.00, +0.44** | 1.00, 0.50 |
| 0.40 | 2 | 0.396, 0.400 | 0.796, 0.450 | **−0.50, −0.06** | 0.99, 1.00 |
| 0.40 | 1 | 0.796, 0.400 | 0.796, 0.450 | **0.00, −0.06** | 1.00, 0.29 |
| 0.20 | 1, 2 | 0.398, 0.200 | 0.796, 0.450 | **−0.50, −0.31** | 1.00, 0.50 |

Under the authors' rule the best and the worst meeting get identical weights. Under the default
rule, the worst is pushed down.

**Saves** `rl_data.json`, `prm_verdicts.json`, `conversations.json`, `results.json` (including
`weights_vs_score` for both rules), `advantages.png`, `critical_by_turn.png`,
`weight_by_score.png`.

**Check:** the warnings when the judge names everything, names nothing, or cannot be read.

## 4.4 Step 3 — train the strategist

<div class="eq">
loss = mean over meetings of (1/T) Σ<sub>t</sub> A<sub>t</sub> · NLL(strategy<sub>t</sub> | the strategist's conversation before it)
</div>

1. Play the 45 valid scenarios with the untrained strategist ("before").
2. For each learning rate (1e-5 and 1e-4), start from the same weights and train: 3 epochs, 32
   meetings per step, cosine schedule, 3% warm-up, about 270 optimiser steps.
3. Score each strategy in its own forward pass, on exactly the prompt it was written from.
4. If a negatively weighted strategy already has a loss above 8 (`--negative_nll_cap`), skip it.
   Pushing likelihood down has no natural floor.
5. Play the 45 valid scenarios with each candidate. Reject one whose strategies broke down: less
   than 90% in the right format, more than 10% empty, or uniqueness down by more than 20 points.
6. Keep the best remaining pass rate as `strategist/`.

```bash
python step3_train.py --llm Qwen/Qwen3-8B --strategist Qwen/Qwen3-8B --tuning lora --lora_r 16 --lora_alpha 32 --lr 1e-5 1e-4 --epochs 3 --batch_size 32 --warmup_ratio 0.03 --scheduler cosine --cutoff_len 4096 --negative_nll_cap 8.0 --valid_meetings 45 --seed 1
```

**Saves** `strategist/`, `candidates/lr_*/`, `train_log.json`, `valid_conversations.json`,
`loss.png`, `nll.png`, `lr.png`, `valid_before_after.png`.

**Check:** `nll.png`. The strategies pushed up should fall and those pushed down should rise,
without running away.

**One copy of the model.** The adapters sit on the dialogue model's own weights and are switched
off whenever it speaks as a participant.

## 4.5 Step 4 — the test set

```bash
python step4_evaluate.py --llm Qwen/Qwen3-8B --policy rl --split test --strategy_temperature 0.7 --seed 1
```

| row | `--policy` |
|---|---|
| **EPO** | `rl` |
| untrained strategist (the paper's "w/o RL") | `base` |
| no strategist (the control) | `none` |

Saves `conversations.json`, `strategies.json`, `results.json`, `paper_table.txt` and two plots.
A second round repeats steps 1–3 with `--round 2` on step 1.

## 4.6 Decisions

| | decision | used here | other option |
|---|---|---|---|
| E1 | tuning | **LoRA**, rate chosen on valid | `--tuning full --lr 1e-6` (the authors') |
| E2 | score in training | verifier pass rate | – |
| E3 | judge | the shared local model | `--prm Qwen/Qwen3.5-9B` |
| E4 | who writes round-1 strategies | the untrained strategist | `--strategist Qwen/Qwen3.5-9B` |
| E5 | a strategy at the settlement | yes | `--no_settle_strategy` |
| E6 | rounds | 1 | `--round 2` |
| E7 | meetings per train scenario | **4** | `--rollouts 2` |
| E8 | weight normalisation | **over the whole set** | `--advantage_norm trajectory` |

## 4.7 Is this EPO?

Kept: the free-text action space, the strategist's prompt and conversation, the hand-off
sentence, the judge's prompt and output format, γ, the loss, the schedule, no supervised warm start.

**Deviations to report**

1. **The weighting rule.** Three changes: a named strategy earns the meeting's score instead of 1;
   a per-scenario baseline is subtracted, so weights can be negative; weights are scaled over the
   whole set. `--judge_reward one --advantage_baseline none --advantage_norm trajectory` is the
   authors' rule exactly; the self-test checks it against their code on 2,000 cases.
2. **LoRA** instead of full fine-tuning.
3. **Qwen3-8B** for all three roles, where the paper uses Llama-3-8B and GPT-4o.
4. **Only the chair** has a strategist.
5. **One forward pass per strategy**, because Qwen3's chat template formats the turn being written
   differently from past turns. Same loss.

**Against the older implementation:** free-text strategies with no act tag (the old tags were
unparseable in 44.8% of cases); offline reward-weighted likelihood instead of online REINFORCE; no
supervised stage; selection on valid, never on test.

## 4.8 What to expect

- **The judge is the weakest part:** an 8B model picks which strategies mattered.
- **The learning rate is chosen on 45 sampled meetings.** Read the choice as "not broken", not "best".
- **Cost:** 2,880 meetings (roughly 31,000 calls) + 2,880 judge calls + 135 valid + 335 test meetings.
- **Not tested:** `strategist.py` on a GPU or with Qwen3-8B. It has run on a small random model.
