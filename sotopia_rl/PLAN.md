# Sotopia-RL on the new CSA dataset: plan

> Written for the previous version of the dataset (commit `448233552979`: train 675, test 380).
> The code now uses `data_new.zip` (train 720, valid 45, test 335). Dataset facts, counts and
> costs below are the old ones; the current ones are in `README.md`.
> A turn may now reveal one fact (`--max_reveals_per_turn 1`), as in the main environment.

> **Status: implemented** (see README.md). Chosen: the alternative column for R1, R2, R3,
> R6, R7, R8, R9, R14; the default for R4, R5, R10, R11, R12, R13, R15. Where the code
> differs from this plan (R5's judge scale is SOTOPIA's −5..5, not 0–10; R6's computed
> rule also credits the chair turn that asked; step names and options), README.md is
> the reference. The commands below are the plan's, not the final ones.

Sotopia-RL: Yu, Qi et al., arXiv 2508.03905 (v3, Oct 2025). Code: `sotopia-lab/sotopia-rl`.
Utterance-level, multi-dimensional rewards → a reward model → single-turn GRPO.

Sources read for this plan:

- the paper (v3): method (§3–4), settings (§5), ablations (§6–7, Tables 2, 4–8), training
  details (App. E), attribution prompts and formulas (App. H);
- the authors' code: `prompter/` (attribution prompts, `one_pass_instructions.py`,
  `generic_templates.py`, the reward formulas), `scripts/data_process/`,
  `scripts/train_{sft,rm,grpo}.{py,sh}`, `sotopia_rl/{rm,sft,grpo}_trainer.py`,
  `sotopia_rl/data.py`, the accelerate configs, `evals/`;
- the old implementation `CSA/baselines/sotopia_rl/` and its results;
- this project's `sotopia_omega/` (served expert, corpus builder, LoRA student,
  four-step layout) and `eto/` (training code).

Dataset: `anusa-saha/Coevolving_Social_Agents_Pipeline/new_dataset`, commit
`448233552979`, 1100 scenarios, same files and split as the other baselines.

## What Sotopia-RL is, in one paragraph

GPT-4o plays 100 SOTOPIA scenarios against itself. An LLM judge scores each episode per
dimension (goal, relationship, knowledge, 0–10). GPT-4o then reads the **whole finished
episode** and gives every utterance of one agent an importance score per dimension (0–3);
the utterance's reward is `r_t,d = G_d · A_t,d / 3` ("direct attribution", Eq. 3). Each
dimension is min-max normalised and the three are averaged with equal weights (Eq. 4).
Qwen2.5-7B is cloned on the GPT-4o episodes (behaviour cloning, BC), a reward model
(Qwen2.5-7B + LoRA, scalar head, MSE) is fitted to `(history, utterance) → r_t`, and the BC
policy is trained with **single-turn GRPO**: for a fixed dialogue state, 16 candidate
utterances are sampled, the reward model scores each, and GRPO pushes towards the better
ones. No environment is played during RL. At test time the policy plays one side against
a partner with a plain prompt.

## Proposed layout

Self-contained like `sotopia_omega/`: own copy of the data, split, meeting rules, verifier,
metrics, served-expert client and LoRA code, with the parity self-test against `common/`.

```
sotopia_rl/
  data/ data.py verifier.py oracle.py meeting.py metrics.py runlog.py llm.py mock_llm.py
  prompts.py info_metrics.py compare.py config.py evaluate.py
  paper_prompts/       the authors' attribution texts, verbatim
  attribution.py       episode scores G_d; the attribution prompt; parse; r = G * A / 3
  labels.py            per-dimension min-max, weighted mean; label statistics
  student.py           policy + reward model on one base: LoRA adapters, scalar head
  training.py          BC loop, RM loop (MSE, pair-ranking accuracy), GRPO loop
  step1_collect.py     STEP 1  expert self-play on train, episode scores, attribution
  step2_train.py       STEP 2  BC -> reward model -> GRPO (three stages, one command)
  step3_validate.py    STEP 3  every checkpoint on valid; the RM on held-out states
  step4_evaluate.py    STEP 4  one row on the full test set
  selftest.py smoke_test.py README.md requirements.txt
```

Step 1, 3 and 4 run on the laptop with the scripted model; step 2 is PyTorch and is tested
only on the training machine (`smoke_test.py` with a tiny random model).

---

## 1. Changes to the dataset (what matters for Sotopia-RL)

Measured on the train split (675 scenarios).

| | SOTOPIA (paper) / old CSA data | new CSA dataset | consequence |
|---|---|---|---|
| parties | 2, each with its own goal | 5, 6 or 7 (225 each), one shared decision; 4,050 participants in train | one goal for everyone: the decision; attribution is per participant, G is per meeting |
| turns | up to 20, each agent ~10 utterances | 7–12 actions: chair opens, each other speaks once, the chair may speak again (395 of 675), 1–3 more turns, the settlement | **2–3 actions per chair, 1–2 per other participant**: "which of my utterances mattered" has 1–3 candidates |
| actions | free text | the chair speaks or settles (a JSON decision); the others answer `{say, reveal}` | the settlement is the chair's most important action and is a different kind of output |
| episode outcome | GPT-4o judge per dimension, 0–10 | deterministic verifier (pass rate, content, provenance); needed facts on the record are exact | **Goal and Knowledge need no judge** (R5); Relationship has no counterpart (finding F2) |
| how a fact reaches the record | free text | explicit `reveal` ids, gated by each fact's trigger | the attributor can be told exactly which turn put which fact on the record |
| training scenarios | 100 Sotopia-π scenarios, 1 GPT-4o episode each | 675 | about 5,650 actions per pass over train (1,745 chair, 3,904 others) |

## 2. Changes to the older implementation (`CSA/baselines/sotopia_rl/`)

| | old | planned |
|---|---|---|
| attribution | **computed**: a rule credits the turn whose request surfaced a decisive fact; zero LLM calls | the paper's **LLM attribution**: the attributor reads the finished meeting and scores each action 0–3 per dimension; `r = G · A / 3` (R6); the computed rule kept as a switch |
| dimensions | pool / use / cover (own inventions) | the paper's Goal / Knowledge / Relationship, mapped in R5 |
| who generates episodes | Qwen self-play, 6 rollouts, best 2 kept | a stronger expert, as GPT-4o in the paper (R3); episodes per scenario R4 |
| who is trained | the chair | R1 |
| settlement candidates in GRPO | scored exactly by the verifier | scored by the reward model like every other action (R8) |
| reward model gate | used only if pair-ranking ≥ 0.60, else a one-step lookahead | the reward model always (the paper has no gate); pair-ranking reported (R13) |
| training | LoRA r16, own settings | the paper's settings (R9–R11) |
| rows | untrained, SFT, SFT+GRPO | untrained, BC, Goal-RL, **Sotopia-RL** (the paper's comparison) (R12) |
| data | 3 then 11 domains, 3–5 agents, 154 test scenarios | new dataset, 380 test meetings |

**Old results** (Qwen2.5-7B, 154 test scenarios, pass rate): untrained chair 0.408, SFT
0.392, SFT + GRPO **0.354** — GRPO lowered the score, the reward model's pair-ranking was
0.651 and 23 % of GRPO groups had no gradient. That run is the main warning for this one
(finding F5).

## 3. Why this is faithful

- **The pipeline is the paper's, stage by stage:** stronger-model episodes → episode score
  per dimension → offline attribution with the whole episode in view → `r = G · A / 3` →
  min-max per dimension, 1:1:1 mean → BC → reward model (MSE on `(history, action) → r`) →
  single-turn GRPO with 16 candidates scored by the reward model → plain-prompt evaluation.
- **The attribution prompt is the authors'**, stored verbatim, with listed edits (two
  agents → a named participant in a meeting; "social goal" → the meeting's decision; the
  dimension descriptions for this task); the self-test checks every edit applies once.
- **Offline, not online:** the attributor sees the finished meeting, which is the paper's
  key finding (Table 4: online labels 6.69, offline 7.81).
- **The policy is trained on the plain prompt.** The prompt of every BC example, RM example
  and GRPO state is the shared prompt a plain meeting sends at that turn; nothing of the
  attribution reaches it.
- **The answer key is used only to score training meetings** (G), as the paper's judge
  scores its episodes, and never reaches a prompt.
- **Settings follow the paper; where the code differs, both are listed** (finding F6).

## 4. Is it ideal Sotopia-RL with only the dataset changed?

No.

| paper | here | why |
|---|---|---|
| GPT-4o generates, Qwen2.5-7B learns | a served expert generates, Qwen3-8B learns (R3) | same idea; Qwen3-8B is every baseline's model |
| G from an LLM judge for every dimension | Goal and Knowledge exact; Relationship judged or dropped (R5) | the verifier exists; a meeting has no relationship outcome of its own |
| ~10 utterances per agent to attribute over | 1–3 per participant | the turn protocol |
| utterances only | the settlement is an action too (R7, R8) | it decides the score |
| policy plays one side vs a partner | R2 | the others are the shared environment |
| GPT-4o judge metrics (Goal, Rel, Kno, ...) | pass rate, solved, content, provenance, information metrics | shared scoring |

Kept unchanged: direct attribution, the 0–3 scale, `G · A / 3`, per-dimension min-max and
equal weights, BC warm-up, MSE reward model on `(history, action)`, single-turn GRPO with 16
generations and β 0.04, offline states, plain-prompt evaluation.

---

## Findings so far (before any code)

**About this task**

- **F1. Attribution has little to choose between.** A chair has 2–3 actions, another
  participant 1–2. With one action, `A` only rescales `G`; the reward is then close to the
  meeting score, i.e. close to uniform attribution, which is the paper's weakest variant
  (Table 5: uniform 5.61 vs direct 7.21). The utterance-level part of the method has less to
  work with here than in SOTOPIA. Step 1 must report the label distribution per role and how
  often a participant's actions all get the same score.
- **F2. Relationship has no counterpart.** The meeting is cooperative and has no relational
  outcome. Options: let the expert judge each participant's relationship conduct with
  SOTOPIA's rubric (keeps the paper's three dimensions, one call per meeting), or drop it
  (Goal + Knowledge). Paper's Table 7: weights matter by ±0.5; Rel alone 7.24.
- **F3. The settlement is a different kind of action.** A JSON decision scored by checks.
  The reward model has to rate free speech and settlements on one scale; the old build
  bypassed it with the verifier. R8.
- **F4. The reward model is trained on expert actions and asked to rate the policy's.** In
  single-turn GRPO all 16 candidates come from the BC policy; if they differ in ways the
  expert's actions never did, the reward model is extrapolating. Step 2 must log the
  reward spread inside groups, the share of groups with no spread, and the RM's held-out
  pair-ranking accuracy; step 3 shows BC and GRPO side by side.
- **F5. On the old data GRPO lowered the score** (SFT 0.392 → GRPO 0.354, untrained 0.408).
  Expect the BC row to move first and GRPO to be fragile; compare paired, scenario by
  scenario (`compare.py`), and keep the BC row in the table.
- **F6.** Paper against the released code:
  (a) RM: lr 4e-5, LoRA r8 α16 dropout 0.05, 60 epochs / 8,000 steps in the paper; lr 1e-5,
  r8 α32 dropout 0.1 on q/v projections only, 30 epochs, effective batch 40 in `train_rm.sh`.
  (b) BC: "500 training steps" in the paper; `--num_epochs 500` in `train_sft.sh`; no
  best-checkpoint selection in the trainer, although GRPO loads `best-checkpoint`.
  (c) GRPO: 2 epochs, batch 4 in the paper; default 3 epochs, 12 prompts per step
  (4 × 6 GPUs × 8 accumulation / 16) in the script; β, temperature and maximum completion
  length are not set (TRL defaults); `--num_grpo_epochs` and `--response_length` are
  ignored. (d) The attribution scale: App. H.2 says "between 0 and 10" while its guidelines
  and the code's default are 0–3; the processing script divides by 3 whatever scale was
  used. (e) The multi-dimension combination (Eq. 4) is **not in the released code**; the
  min-max range (per dataset or per episode) is not stated. (f) The RM data file has no
  `input` key but the RM dataset reads one; the README's commands do not run as written.
  (g) One attribution call per agent and episode, no temperature set, up to 5 retries when
  the number of scores is wrong. Planned: the paper's numbers where it states them, the
  code's where it does not (0–3, `/3`, β 0.04, one call), min-max over the whole dataset.
- **F7. A random split of examples** puts actions of one meeting on both sides of the RM's
  held-out set; the pair-ranking accuracy must be measured on held-out scenarios.

**Carried over**

- **F8.** The others' reveals are sampled, so one meeting's G is partly luck; attribution
  spreads that luck over the actions. More episodes per scenario (R4) average it out.
- **F9.** With every participant trained (R1), the reveal rule still holds at test time: a
  fact can be revealed only when its condition is met.

---

## The four commands (as planned)

Run from inside `sotopia_rl/`. Every value shown would be the default.

**1. Collect and attribute** (train 675 scenarios)

```bash
python step1_collect.py --expert_llm api:qwen/qwen3-235b-a22b-2507 --episodes_per_scenario 1 --dimensions goal,knowledge,relationship --attribution_scale 3 --attribute chair --expert_temperature 0.8 --split train --seed 1 --workers 8
```

Saves `episodes.json` (every meeting turn by turn, its verifier result, each dimension's G,
each attribution reply and the parsed scores), `labels.jsonl` (one row per action: plain
prompt, action, per-dimension reward, combined label), `results.json` (G per dimension,
label distribution per role and dimension, share of participants whose actions all got
the same score, parse failures, calls and tokens), and `G_by_dimension.png`,
`labels_by_role.png`, `attribution_vs_reveals.png` (does the attributor credit the turn
that put a needed fact on the record?), `label_hist.png`.

**2. Train: BC → reward model → GRPO** (GPU)

```bash
python step2_train.py --labels_run train --llm Qwen/Qwen3-8B --bc_lr 1e-4 --bc_steps 500 --bc_batch_size 2 --rm_lr 4e-5 --rm_steps 8000 --rm_batch_size 1 --lora_r 8 --lora_alpha 16 --lora_dropout 0.05 --cutoff_len 4096 --grpo_lr 5e-6 --grpo_epochs 2 --grpo_batch_prompts 4 --num_generations 16 --beta 0.04 --grpo_temperature 1.0 --weights 1,1,1 --seed 1
```

Saves `bc/`, `rm/`, `grpo/` adapters (one per epoch for GRPO), `bc_log.json`, `rm_log.json`
(train and held-out MSE, held-out **pair-ranking accuracy** on held-out scenarios),
`grpo_log.json` (per step: mean reward, reward spread inside groups, share of groups with
no spread, KL, loss, completion length), `grpo_samples.json` (every candidate and its
score, for reading), `loss_bc.png`, `rm_mse.png`, `rm_pair_rank.png`, `grpo_reward.png`,
`grpo_kl.png`, `grpo_zero_spread.png`.

`--weights 1,0,0` gives the **Goal-RL** row (BC and the episodes are reused with `--bc_from`).

**3. Validate** (45 valid scenarios, plain prompts)

```bash
python step3_validate.py --train_run train --checkpoints all --split valid --temperature 0.8 --seed 1
```

Untrained, BC, every GRPO epoch on the same seeds; the reward model's scores against the
verifier on these meetings. `valid_table.txt`, `valid_by_checkpoint.png`, `rm_vs_verifier.png`.

**4. The full test set** (380 meetings = 180 seen + 200 unseen)

```bash
python step4_evaluate.py --arm grpo --train_run train --split test --temperature 0.8 --seed 1
```

`--arm untrained | bc | grpo | teacher` (teacher = the expert itself, a reference). Saves
`results.json`, `conversations.json`, `turns.json`, `paper_table.txt`, `info_metrics.json`,
plots. `compare.py` gives the paired table.

Rows: untrained · BC · Goal-RL · **Sotopia-RL** (· teacher, reference).

Cost of step 1 (defaults): self-play 5,650 calls; G for Relationship 675; attribution 3
calls per chair (one per dimension) = 2,025; about **8,350 calls**. With every participant
attributed (R1 alternative): 4,050 participants x 3 = 12,150, about 18,500 in all. Step 2: GRPO 2 epochs × ~1,750 chair states ×
16 = 56,000 generations (every participant: ~180,000).

---

## Decisions

| | decision | default (recommended) | alternative |
|---|---|---|---|
| **R1** | whose actions are attributed and trained | the chair only, as in PPDPP, EPO, ETO | every participant (the paper attributes and trains both agents' utterances; as chosen for Sotopia-ToM and SOTOPIA-Ω); 3× the labels and GRPO states |
| **R2** | who the policy plays at test | the chair; the others are the base model (the paper's "partner") | every participant (not comparable with the others) |
| **R3** | who generates the episodes | `api:qwen/qwen3-235b-a22b-2507`, a stronger expert, as GPT-4o in the paper (same as SOTOPIA-Ω) | `Qwen/Qwen3-8B` self-play (old build; BC then clones itself) |
| **R4** | episodes per train scenario | 1, as in the paper | 4, every one labelled (averages out the luck of F8; 4× step-1 cost) |
| **R5** | the dimensions and their G | Goal = verifier pass rate; Knowledge = share of needed facts on the record; Relationship = the expert's 0–10 judgement of each participant's conduct with SOTOPIA's rubric | Goal + Knowledge only, equal weights |
| **R6** | attribution | the paper's: the expert reads the finished meeting and scores each action of one participant 0–3 per dimension, one call per participant and dimension; `r = G · A / 3` | computed: credit the action that put a needed fact on the record (old build; zero calls; not the paper's method) |
| **R7** | does the settlement get a label | yes, like any action ("even if the utterance is the end of the conversation", the authors' prompt) | no: the settlement is cloned in BC but not trained by GRPO |
| **R8** | settlement candidates in GRPO | scored by the reward model, like every action | scored exactly by the verifier (old build; uses the answer key during RL) |
| **R9** | BC | the paper's: lr 1e-4, batch 2, 500 steps, LoRA r8 α16 dropout 0.05, cutoff 4096 | 3 epochs over the episodes (about 2,600 steps), lowest held-out loss |
| **R10** | reward model | the paper's: Qwen3-8B + LoRA r8 α16 dropout 0.05 + scalar head, MSE, lr 4e-5, batch 1, 8,000 steps; held-out by scenario, checkpoint by pair-ranking accuracy | the code's: lr 1e-5, r8 α32 dropout 0.1, q/v only, effective batch 40, 30 epochs |
| **R11** | GRPO | the paper's: lr 5e-6, 4 states per step, 16 generations, 2 epochs, β 0.04, temperature 1.0, LoRA on the BC adapter in bf16 | QLoRA 4-bit base as in the paper (changes the base the others play with unless loaded twice) |
| **R12** | rows | untrained, BC, Goal-RL, Sotopia-RL, teacher | also single-dimension rows (Kno-RL, Rel-RL) and uniform / scaled attribution (the paper's ablations; one GRPO run each) |
| **R13** | if the reward model ranks badly | report it and train anyway (the paper has no gate) | stop before GRPO when held-out pair-ranking < 0.6 (old build) |
| **R14** | test decoding | the shared sampled settings (0.8 / 0.95 / 20) for every participant | the policy greedy |
| **R15** | seeds | 1, paired comparison | 3 per row |

Shared settings, unchanged and still unconfirmed: the split, `Qwen/Qwen3-8B`, the turn
protocol, no limit on reveals per turn.

## Implementation order once approved

1. Copy the environment, the served-expert client and the LoRA student from
   `sotopia_omega/`; parity self-test against `common/`.
2. `paper_prompts/`, `attribution.py`: the authors' texts verbatim, the edits, the parser,
   `G · A / 3`; self-tests on hand-made meetings.
3. `step1_collect.py` with the scripted model; label statistics and plots.
4. `student.py`, `training.py`: scalar head, MSE, pair-ranking, GRPO (group-normalised
   advantages, clipped ratio, KL to the BC adapter); tiny-model path for the smoke test.
5. Steps 2–4, `compare.py`, the smoke test, the README.
