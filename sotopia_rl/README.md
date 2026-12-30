# Sotopia-RL on the new CSA dataset

Sotopia-RL (Yu, Qi et al., *Sotopia-RL: Reward Design for Social Intelligence*, arXiv
2508.03905 v3; code `sotopia-lab/sotopia-rl`), rebuilt from scratch for the 1100-scenario
CSA dataset. This folder needs nothing outside itself.

The method in four lines: play episodes and score each one per dimension (G); give every
utterance a share of that score with the whole episode in view (offline attribution, `r =
G · A`); combine the dimensions into one label and train a reward model on (state,
utterance) → label; behaviour-clone the episodes, then improve the policy with single-turn
GRPO against the reward model.

```
python selftest.py      # 17 checks, a few minutes, no GPU
python smoke_test.py    # every step end to end on a few scenarios (run it on the GPU machine)
```

Models are read from `MODELS_DIR` (default `/workspace/models`), where `python
download_models.py` in the folder above puts them. 32
meetings are played at once and their replies generated in batches (`--workers`, and the
environment variable `GEN_BATCH`); with vLLM 128, see the README of the folder above.

## The four commands

Run from inside `sotopia_rl/`. Every value shown is the default.

**1. Play the episodes and label every action** (720 train scenarios)

```bash
python step1_collect.py --run_name episodes --episode_llm "" --episodes_per_scenario 1 --judge_llm "" --judge_temperature 0 --attribution computed --temperature 0.8 --top_p 0.95 --top_k 20 --advisor_max_tokens 160 --chair_max_tokens 96 --settle_max_tokens 768 --seed 1
```

**2. Train: BC → reward model → GRPO**, then the Goal-RL row from the same BC

```bash
python step2_train.py --run_name sotopia_rl --collect_run episodes --stages bc,rm,grpo --weights 1,1,1 --bc_lr 1e-4 --bc_batch_size 2 --bc_epochs 3 --rm_lr 4e-5 --rm_batch_size 1 --rm_steps 8000 --grpo_lr 5e-6 --grpo_batch_states 4 --num_generations 16 --grpo_epochs 2 --beta 0.04 --grpo_temperature 1.0 --lora_r 8 --lora_alpha 16 --lora_dropout 0.05 --cutoff_len 4096 --probe_meetings 10 --seed 1
python step2_train.py --run_name goal_rl --collect_run episodes --stages rm,grpo --bc_from sotopia_rl --weights 1,0,0 --seed 1
```

**3. Every checkpoint on the valid split** (45 scenarios; nothing is selected)

```bash
python step3_validate.py --train_run sotopia_rl --split valid --who all --student_temperature 0 --seed 1
```

**4. The full test set** (335 = 135 seen + 200 unseen), one run per row, then the paired
comparison

```bash
python step4_evaluate.py --arm untrained --split test --who all --student_temperature 0 --seed 1
python step4_evaluate.py --arm bc --train_run sotopia_rl --split test --seed 1
python step4_evaluate.py --arm grpo --train_run sotopia_rl --split test --seed 1
python step4_evaluate.py --arm grpo --train_run goal_rl --split test --seed 1
python step4_evaluate.py --arm teacher --split test --seed 1
python compare.py --runs untrained bc_sotopia_rl grpo_sotopia_rl grpo_goal_rl --baseline untrained
```

A run that dies can be restarted with the same `--run_name` (steps 1, 3, 4 pick up where
they stopped; step 2 starts again). A finished run refuses to be overwritten, and a run
cannot be continued with other settings.

## What every step saves

Every run: `runs/<step>/<run_name>/config.json` (every setting, the dataset's name and sha256, the
split's checksum, the command), `log.txt`, `results.json`, `conversations.json`.

| step | conversations.json | results.json and the rest |
|---|---|---|
| 1 | every episode turn by turn; each labelled turn carries `rl` = {A, r per dimension, the facts and checks it was credited with}; each episode `rl` = {G, the judge's reply, who it could not score} | `labels.jsonl` (one row per action: the plain prompt, the action, the record before it, r per dimension); episode scores; G and r per dimension and role; judge failures; `rewards_by_dimension.png`, `episode_scores_goal.png`, `episode_scores_knowledge.png`, `coverage_by_turn.png` |
| 2 | `--probe_meetings` valid meetings played before training, after BC and after each GRPO epoch | `bc/ rm/ grpo/` adapters, `checkpoints/`, `bc_train_log.json`, `bc_eval_log.json`, `rm_train_log.json`, `rm_eval_log.json` (held-out MSE, MSE of predicting the mean, pair-ranking), `rm_predictions.json`, `grpo_log.json` (reward mean and spread, skipped groups, KL, loss, length per step), `grpo_samples.jsonl` (every candidate, its action, score and advantage), `bc_loss.png rm_loss.png rm_eval.png grpo_reward.png grpo_kl.png probes.png` |
| 3 | every row's 45 meetings | per row: Pass Rate, Solved, Content, Prov., turns (total, seen/unseen, per domain, per participant count), information metrics, behaviour; paired comparison against BC; `paper_table.txt`, `turns.json`, plots |
| 4 | 335 meetings | as step 3 for one row; `compare.py` gives the paired differences with bootstrap intervals and sign tests |

## 1. What changed in the dataset, for this method

- A meeting is cooperative, 5–7 participants, one chair who records a decision; the score
  is the verifier's checks (content + provenance), not an LLM judge. Goal and Knowledge
  are therefore **measured** here, not judged; only Relationship needs a judge.
- Few actions per participant: the chair speaks 2–3 times and settles, each other
  participant 1–2 times (train: 5,289 spoken turns + 720 settlements). Attribution has
  little to choose between inside one participant (finding F1).
- An action is either speech (chair), `{"say", "reveal"}` (others; a reveal is accepted
  only for the speaker's own unrevealed fact), or the settlement JSON.
- Split and protocol are the ones every baseline uses (train 720 / valid 45 / test 335).

## 2. What changed against the older implementation (`CSA/baselines/sotopia_rl/`)

- Everything is rebuilt; the meeting, prompts and scoring are word for word the shared
  ones (`selftest.py` compares them with `common/` on all 1100 scenarios).
- Three dimensions with real G (the old build had a single goal score).
- Attribution credits the chair turn that asked as well as the turn that revealed (the old
  build credited only the revealing turn); the paper's LLM attribution is a switch.
- Every participant's actions are labelled and trained, and the policy plays every
  participant (old build: the chair).
- The reward model is held out by scenario and selected by within-meeting pair-ranking;
  no gate by default (old build: a 0.6 gate).
- GRPO candidates are turned into actions by the meeting's own rule
  (`meeting.parse_advisor_reply`, factored out unchanged) before scoring.
- Conversations and results are saved at every step, training included.

## 3. Why this is faithful

- **Rewards:** `r_t,d = G_d · A_d(t)` per dimension (paper Eq. 3), offline (the whole
  episode in view), per-dimension min-max then the weighted mean (Eq. 4), 1:1:1 for
  Sotopia-RL and 1:0:0 for Goal-RL — the paper's two main RL rows.
- **Reward model:** the paper's (LoRA r8 α16 d0.05, MSE, lr 4e-5, batch 1, 8,000 steps),
  a scalar head on the last position of the same base.
- **Policy:** BC on the episodes, then single-turn GRPO on the episodes' states with the
  paper's lr 5e-6, 4 states × 16 generations, 2 epochs; β 0.04 and temperature 1.0 are
  TRL's defaults, which the released script leaves in place. The final checkpoint is
  reported, as in the paper.
- **Untrained, BC, Goal-RL, Sotopia-RL, teacher** are the paper's rows.

## 4. Is this the ideal Sotopia-RL with only the dataset changed? No — where it differs

| | here | the paper | why |
|---|---|---|---|
| episode model (R3, chosen) | Qwen3-8B playing itself | GPT-4o | chosen; `--episode_llm Qwen/Qwen3.5-9B` gives another expert. BC then clones the model's own unfiltered samples, so the BC row may barely move |
| attribution (R6, chosen) | computed from the record: a needed fact credits the turn that revealed it and the chair's last turn before it | GPT-4o reads the episode and scores each utterance 0–3 | chosen; exact and free, but not the paper's method. `--attribution llm` is the paper's (prompt paraphrased from App. H, the authors' 0–3 scale, `/3`) |
| Relationship (R5) | Qwen3-8B judges every participant −5..5 (SOTOPIA's relationship range and rubric, paraphrased) from the public transcript, one call per meeting; unreadable → 0, counted | SOTOPIA's GPT-4o evaluator | the meeting has no relational outcome of its own (F2). PLAN.md wrote "0–10"; −5..5 is SOTOPIA's actual range for this dimension, and min-max normalisation removes the scale |
| whose actions (R1, chosen) | every participant's | both agents' | the same |
| who the policy plays (R2, chosen) | every participant | the evaluated agent, partner fixed | chosen; this row is **not comparable** with the chair-only baselines (PPDPP, EPO); `--who chair` gives that row |
| settlement (R7, R8, chosen) | cloned in BC, no label, not a GRPO state; `--label_settlement` labels it, and then GRPO scores settlement candidates with the verifier (`--settle_reward verifier`) | every utterance labelled | a settlement is a JSON decision, not speech (F3) |
| BC (R9, chosen) | 3 epochs over every action, lowest held-out loss | 500 steps, batch 2 | chosen; `--bc_steps 500` gives the paper's |
| test decoding (R14, chosen) | greedy for every participant | sampled | chosen; `--student_temperature -1` gives the shared 0.8 |
| GRPO base | bf16 + LoRA, one base model serving policy, frozen BC reference and reward model as three adapters | QLoRA 4-bit | same function; one 8B copy in memory |
| seeds (R15) | 1, paired by scenario | — | — |

## Decisions (as chosen)

| | decision | used here | switch for the other column |
|---|---|---|---|
| R1 | whose actions are labelled and trained | **every participant** (alternative) | — (the chair-only corpus is not built) |
| R2 | who the policy plays at test | **every participant** (alternative) | `--who chair` |
| R3 | who plays the episodes | **Qwen3-8B self-play** (alternative) | `--episode_llm Qwen/Qwen3.5-9B` |
| R4 | episodes per scenario | **1** (default) | `--episodes_per_scenario 4` |
| R5 | dimensions | **Goal, Knowledge, Relationship** (default) | `--weights 1,1,0` |
| R6 | attribution | **computed** (alternative) | `--attribution llm` |
| R7 | settlement labelled | **no** (alternative) | `--label_settlement` (step 1) |
| R8 | settlement candidates scored by | **the verifier** (alternative; only with R7's switch) | `--settle_reward rm` |
| R9 | BC | **3 epochs, best held-out** (alternative) | `--bc_steps 500` |
| R10 | reward model | **the paper's** (default) | `--rm_lr 1e-5 --lora_alpha 32 --lora_dropout 0.1` (the code's, approximately) |
| R11 | GRPO | **the paper's** (default) | — |
| R12 | rows | **untrained, BC, Goal-RL, Sotopia-RL, teacher** (default) | other `--weights` give the single-dimension rows |
| R13 | reward-model gate | **none** (default); warns below 0.6 pair-ranking | `--rm_gate 0.6` |
| R14 | test decoding | **greedy** (alternative) | `--student_temperature -1` |
| R15 | seeds | **1** (default) | `--seed` |

## Findings to keep in mind when reading the results

- **F1. Little to attribute.** Each participant acts 1–3 times; within one participant
  attribution mostly rescales G. Step 1 reports the reward per role and the share of
  episodes in which every action gets the same goal+knowledge reward.
- **Chair turns collect most of the reward.** A chair turn is credited with every needed
  fact revealed before the chair speaks again; the opening usually precedes most reveals.
  On scripted episodes the chair's mean knowledge reward is ~4× a participant's. That is
  the rule doing what it says (the request is credited), but the reward model will learn
  "chair turns are worth more" first; within-meeting pair-ranking is measured across both.
- **Relationship** is a judge's opinion of a cooperative meeting; if its scores hardly
  vary, step 1 warns and that dimension is only a per-participant offset.
- **F4. The reward model is asked about the policy's actions, trained on the episodes'.**
  `grpo_log.json` records the reward spread inside groups and the share of groups with
  none (skipped: no advantage); `grpo_samples.jsonl` has every candidate to inspect.
- **F5. On the old data GRPO lowered the score** (SFT 0.392 → GRPO 0.354). Read BC and
  GRPO side by side (step 3, `compare.py`).
- **Self-play + one unfiltered episode** (R3, R4): BC clones Qwen3-8B's own samples, so BC
  ≈ untrained is the expected outcome; the released code's BC file is named `top_2`,
  which suggests the authors filtered — the paper does not say so.
- **The teacher row** is the untrained model sampled at 0.8 instead of greedy (same
  weights, R3). It is kept as the paper's reference row; say so in the table.
- **Not comparable:** the policy plays every participant, greedy — not the chair-only,
  sampled rows of the other baselines.

**Paper against the released code** (where they differ, the paper's numbers are used, and
the code's where the paper is silent): RM lr 4e-5 vs 1e-5, α16 vs 32, dropout 0.05 vs
0.1, all linear layers vs q/v; BC "500 steps" vs `--num_epochs 500`; GRPO 2 epochs batch
4 vs 3 epochs and 12 prompts per step, β / temperature / completion length not set (TRL
defaults); attribution scale "0–10" in App. H.2 vs 0–3 in its guidelines and code; the
Eq. 4 combination is not in the released code and the min-max range is not stated (here:
over all labelled actions of the run).

## Cost (Qwen3-8B on one GPU)

| step | work |
|---|---|
| 1 | ~6,010 utterances + 720 judge calls (+ ~12,950 with `--attribution llm`) |
| 2 BC | ~5,400 training actions × 3 epochs / batch 2 ≈ 8,100 steps |
| 2 RM | 8,000 steps of one sequence |
| 2 GRPO | ~5,289 states / 4 × 2 epochs ≈ 2,645 steps; each 64 candidates sampled in batches of up to `GEN_BATCH` + 64 reward-model passes + 64 reference passes + 64 backward passes (~169k candidates in all: the expensive part). `--grpo_max_states` caps it |
| 2 probes | 10 valid meetings × (2 + epochs) |
| 3 | 45 meetings × (2 + epochs) rows |
| 4 | 335 meetings per row |

## Files

| file | what |
|---|---|
| `step1_collect.py` … `step4_evaluate.py`, `compare.py` | the steps |
| `config.py` | every setting, its source (paper / released code / chosen decision) |
| `episode.py` | one plain meeting |
| `attribution.py` | G per dimension, the computed and the LLM attribution, `r = G · A` |
| `rl_prompts.py` | the relationship judge and the attribution prompt |
| `labels.py` | actions → training rows (the meeting's own prompts), the combined label, held-out split, pair-ranking |
| `student.py` | policy / reference / reward-model adapters on one base, BC, MSE, GRPO; tiny and scripted stand-ins |
| `evaluate.py` | playing rows, summaries, plots |
| `meeting.py prompts.py verifier.py data.py metrics.py info_metrics.py oracle.py runlog.py llm.py` | the shared environment, copied |
| `mock_llm.py` | the scripted model (shared branches + judge and attributor) |
| `selftest.py`, `smoke_test.py` | the checks |
