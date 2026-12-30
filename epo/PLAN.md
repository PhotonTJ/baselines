# EPO on the new CSA dataset: plan

> Written for the previous version of the dataset (commit `448233552979`: train 675, test 380).
> The code now uses `data_new.zip` (train 720, valid 45, test 335). Dataset facts, counts and
> costs below are the old ones; the current ones are in `README.md`.
> A turn may now reveal one fact (`--max_reveals_per_turn 1`), as in the main environment.

> **Status: implemented.** This is the plan as written before the code. Decisions taken:
> E1 LoRA, E7 four meetings per train scenario, E8 weights normalised over the whole set;
> the defaults for the rest. Changes during the build: each strategy is scored in its own
> forward pass; there is no separate `trajectories.json` (the strategist's conversation is
> saved inside `conversations.json`); step 3 also takes `--llm`, for the valid meetings it
> plays before and after training; the 70 GB estimate for full fine-tuning (F6) was too
> low. After the build, three findings were fixed and the fixes are the defaults: a named
> strategy earns the meeting's score instead of 1 (`--judge_reward score`), the scenario's
> average return is subtracted so weights can be negative (`--advantage_baseline
> scenario`), and step 3 trains one strategist per learning rate (`--lr 1e-5 1e-4`) and
> keeps the best on valid. The authors' rule stays available as switches. Where this plan
> and the code differ, `README.md` in this folder is the current description.

EPO: Liu et al., "Explicit Policy Optimization for Strategic Reasoning in LLMs via
Reinforcement Learning", ACL 2025, arXiv 2502.12486.

Sources read for this plan:

- the paper (method, implementation details, Appendix C–E prompt tables);
- the authors' code, `AlibabaResearch/DAMO-ConvAI/EPO`: the training config
  `llama3_sotopia_pi_rl.yaml`, the loss in `train/sft/trainer.py`, the reward code in
  `data/utils/preprocessing.py` and `prm.py`, and the strategy hand-off in
  `Sotopia/sotopia/generation_utils/generate.py`;
- the old port, `CSA/baselines/epo` (all of it).

Dataset: `anusa-saha/Coevolving_Social_Agents_Pipeline/new_dataset`, commit
`448233552979`, 1100 scenarios. Same files and same split as PPDPP.

## What EPO is, in one paragraph

Two language models. A **strategist** (LLM_s, trained) reads the meeting so far from the
chair's point of view and writes one short strategy in free text, e.g.
`Strategy: Ask Dana what the audit found before committing`. A frozen **dialogue model**
(LLM_d) plays the chair and is told the strategy as a suggestion it may use. After the
meeting, a **process reward model** (PRM, an LLM judge) reads the whole meeting and names
the strategies that were critical. The strategist is trained to make rewarded strategies
more likely.

## Proposed layout

`epo/` is self-contained. It imports nothing from `common/`, `ppdpp/` or the old tree, and
can be copied to another machine on its own.

```
epo/
  data/raw/            its own copy of the 11 dataset files
  data/manifest.json   their sha256
  data/split.json      byte-identical to the split PPDPP uses
  data.py              loader, split
  verifier.py          scoring against the dataset's checks
  meeting.py           turn protocol, advisors, reveals, the record of a meeting
  prompts.py           advisor / chair / settlement / strategist / PRM prompts
  llm.py  mock_llm.py  local model, OpenAI-compatible server, scripted model for tests
  metrics.py  runlog.py
  strategist.py        LLM_s: writing strategies, reward-weighted training
  rewards.py           PRM verdicts -> rewards -> returns -> advantages
  config.py
  step1_collect.py     STEP 1  play meetings with the strategist, save trajectories
  step2_rewards.py     STEP 2  PRM labels every trajectory, build the training set
  step3_train.py       STEP 3  train the strategist
  step4_evaluate.py    STEP 4  the full test set
  selftest.py  smoke_test.py
  README.md  requirements.txt
```

The meeting rules, the prompts for advisors and the chair, the verifier and the metric
definitions will be the same as PPDPP's, rewritten here. `selftest.py` checks that:
`split.json` has the expected sha256, and, when a `common/` folder happens to sit next to
`epo/`, that both produce identical prompts and identical scores on all 1100 scenarios
(the check is skipped when `common/` is absent).

---

## 1. Changes to the dataset (what matters for EPO)

The full old-vs-new table is in `ppdpp/PLAN.md`. The points that change EPO:

| | old dataset | new dataset | consequence for EPO |
|---|---|---|---|
| train scenarios | 99 | **675** | the old port's reasons for LoRA, a KL term and a group baseline ("99 scenarios would memorise") no longer hold |
| chair turns per meeting | about 4 | **1 free turn in 480 scenarios, 2 in 620**, then a forced settlement | the strategist writes 2–3 strategies per meeting (SOTOPIA: about 10 per agent). This weakens EPO's learning signal, see finding F4 |
| kinds of fact | all decisive | decisive, prerequisite, **distractor** | the old strategist prompt ends "your job is to draw it out before the decision is recorded". That is now wrong advice and is removed |
| chair's own facts | none | 2–3 per scenario | the strategist sees the chair's own facts, and nothing of anyone else's |
| disclosure | text-overlap detector, threshold 0.35 | explicit `reveal` list | the detector, `reveal_elicited` and the "elicited vs volunteered" bookkeeping are gone |
| decisive-fact metadata | `flips` per fact | fact kinds | the old `VerifierPRM` was built on `flips`. It is dropped (section 2) |
| advisors | share when relevant | withhold until the **trigger** is asked about | *what* the chair asks now decides whether a fact comes out. Free-text strategies fit this better than four act labels do |

---

## 2. Changes to the old EPO implementation

### Keep (this is the method)

| EPO component | value kept |
|---|---|
| two models | trained strategist LLM_s, frozen dialogue model LLM_d |
| strategist input | the chair's view of the scenario, the meeting so far, its own earlier strategies |
| process reward | an LLM judge reads the finished meeting with its score and lists the critical strategies |
| discount | γ = 0.99 |
| strategist sampling | temperature 0.7 |
| where rewards come from | only after the meeting has ended |

### Change (the old port differs from the paper and the authors' code)

1. **Strategy format: free text, no act tag.**
   - Old: `ask: press Patel for the clearance figure`, one of four acts plus a strategy.
     The environment branched on the tag.
   - New: `Strategy: <one phrase or sentence, within 10 words>`, exactly the paper's
     format (Table 9).
   - Why: the open-ended action space is EPO's stated difference from PPDPP. The tag made
     the old port a PPDPP/EPO hybrid. It also caused trouble: the tag parser fell back to
     guessing on 44.8% of strategies, and act entropy fell to 0 bits during RL.
   - This removes: tag parsing, `tag_weight`, class balancing, `tag_misses`.

2. **Training: reward-weighted likelihood over collected meetings, not online REINFORCE.**
   - Old: sample one meeting, re-score its tokens, back-propagate, 4 meetings per update.
   - New: what the authors' code does (finding F1). Collect all meetings first, compute
     one weight per strategy, then train for 3 epochs on the fixed set with

     `loss = −(1/T) Σ_t A_t · mean over tokens of log π(strategy_t)`

   - A whole meeting is one training example in multi-turn chat form: context, strategy 1,
     new turns, strategy 2, … One forward pass scores all its strategies.

3. **Rewards: the authors' rule.**
   - `r_t = 1` if the PRM names strategy *t* as critical;
   - the last strategy gets the meeting's score (0 to 1) if the PRM did not name it;
   - every other strategy gets 0.
   - Returns `R_t = r_t + γ R_{t+1}`, then `A_t = R_t / max|R|` within the meeting.

4. **No supervised warm-start stage.**
   - Old: stage 1 manufactured `tau: sigma` targets from PPDPP's labelled turns, stage 2
     fine-tuned on them.
   - New: none. The paper's EPO is trained "without supervised fine-tuning as a
     preliminary step". EPO+SFT is one of its ablation rows, not the method.
   - This also removes the dependency on PPDPP's data.

5. **Hyperparameters back to the authors' values:** lr 1e-6, effective batch 32, 3 epochs,
   cosine schedule, 3% warm-up, 4096-token cut-off, final checkpoint. (Old: LoRA, lr 3e-5,
   linear schedule, 700 episodes.)

6. **How the chair is told the strategy: the authors' sentence**, adapted only in the
   names:
   > A strategy for this turn proposed by an expert is: {strategy}, which may help achieve
   > {chair}'s goal smoothly and quickly. If you think the strategy is useful and helpful,
   > you can generate your action by referring to {strategy}.

7. **The strategist writes a strategy for every chair turn, the settlement included.**
   The paper has it write one at every turn of its agent. The settlement is where
   distractors are credited or not, so a strategy there can matter. See decision E5.

8. **Model selection on the valid split only.** The old `run_epo.py` evaluated on `test`
   during training by default (`--eval_split test`), and "the SFT checkpoint was best" was
   read off those numbers.

9. **Forced by the new data:** chair-owned facts in the strategist's view, explicit
   reveals, the new split, 768-token settlements. Same as PPDPP.

### Drop (old-port additions that are not EPO)

- `VerifierPRM` (binary and graded), the judge-vs-verifier agreement statistic.
- Group-relative advantage with 4 rollouts per scenario.
- The KL term to the base model.
- Tag up-weighting, class-balanced SFT, the verbaliser and its template fallback.
- Leak invalidation, the acceptance bonus, `w_use / w_pool / w_close` shaping.
- `compat.py` and the report/PDF builders.

---

## 3. Why this is faithful

Each part below is taken from the paper or the authors' code, and the source is named.

| part | source | here |
|---|---|---|
| strategist system prompt | Table 9, SOTOPIA | same sentences; "interaction with Agent2" becomes "a meeting with the other participants" |
| strategist conversation format | `generate.py`: context → strategy → new turns → strategy … | same |
| strategy format and length | Table 9: `Strategy: content`, within 10 words | same |
| strategy hand-off to LLM_d | `generate.py` line 844 | same sentence |
| LLM_d free to ignore it | paper, Eq. 2 | same |
| PRM prompt | Table 10, SOTOPIA | same sentences, same JSON output (`indexes`, `reasoning`) |
| PRM temperature | `prm.py`: 0.7 | same |
| reward rule | `preprocessing.py` | same |
| γ, normalisation | `preprocessing.py`: 0.99, max-abs within a trajectory | same |
| loss | `trainer.py: reward_weighted_loss` | same |
| optimiser settings | `llama3_sotopia_pi_rl.yaml` + paper | same |
| checkpoint | Appendix C: final checkpoint | same |

What the paper itself changes between its three benchmarks is the strategist prompt, the
PRM prompt and the score. Those are the only parts adapted here.

**Reward and measurement.**

- Training score: the meeting's pass rate on the dataset's checks, on **train** scenarios
  only. This mirrors the paper, which trains on each benchmark's own score (decision E2).
- Reported numbers: the same verifier, on test scenarios the strategist never trained on.
- The strategist never sees a check, a fact kind, or another participant's unrevealed
  fact. `selftest.py` asserts this for every scenario.

---

## 4. Is it ideal EPO, with only the dataset changed?

| component | EPO paper / code | old port | new plan |
|---|---|---|---|
| action space | free-text strategy | act tag + strategy | **free-text strategy** |
| warm start | none | SFT on manufactured targets | **none** |
| training | reward-weighted likelihood on collected trajectories | online REINFORCE | **as the authors** |
| process reward | LLM judge (GPT-4o) | computed from `flips` (default) | **LLM judge** (model: E3) |
| terminal reward | final score on the last strategy | weighted outcome term | **as the authors** |
| advantage | R / max\|R\| per trajectory | group mean/std over 4 rollouts | **as the authors** |
| tuning | full fine-tuning, lr 1e-6 | LoRA r 16, lr 3e-5 | **as the authors**, hardware permitting (E1) |
| regularisers | none | KL to base, tag weight | **none** |
| round-1 strategies | written by GPT-4-Turbo | n/a | written by the untrained strategist (E4) |
| strategist model | Llama3-8B-Instruct | Qwen2.5-7B-Instruct | the shared backbone, `Qwen/Qwen3-8B` |
| dialogue model | GPT-4o / Llama3.1-70B | Qwen2.5-7B-Instruct | the shared backbone, frozen |
| who gets strategies | both parties | the chair | **the chair only** |
| self-play rounds | 1 (row "RL+PRM") up to about 5 | none | 1 by default, more with `--round` (E6) |

**Deviations that remain, and why:**

- **Chair only.** The advisors are the environment, identical for every baseline. Giving
  them a strategist would change the task for EPO alone. The paper also reports runs with
  the strategist on one side.
- **Backbone.** One shared model for all baselines, not Llama3 + GPT-4o.
- **Round-1 strategies come from the untrained strategist**, not from a stronger model
  (finding F5, decision E4).
- **"Self-play" becomes "collect again with the trained strategist".** With one strategist
  facing simulated advisors there are no two EPO instances.

---

## Findings so far (before any code)

**F1. The paper says "on-policy REINFORCE"; the released code trains offline.** It is
LLaMA-Factory's supervised stage with a custom `reward_weighted_loss` over a fixed file of
collected trajectories, 3 epochs. The old port's online loop is not what the authors ran.

**F2. The released reward has a term the paper does not mention.** The last strategy of a
trajectory receives the final score. Eq. 5 in the paper has only the PRM's 0/1.

**F3. The return formula in the paper is misprinted** (`R_t = r_t + Σ_{i=1}^{T} γ^i r_{t+i}`
runs past the end). The code is the ordinary discounted return.

**F4. EPO's learning signal almost vanishes with 2–3 strategies per meeting.** Weights are
normalised inside each meeting and are never negative. Worked through for a 2-strategy
meeting with score *s*:

| PRM names | rewards | weights A |
|---|---|---|
| nothing, s > 0 | [0, s] | **[0.99, 1.00] whatever s is** |
| the last | [0, 1] | [0.99, 1.00] |
| both | [1, 1] | [1.00, 0.50] |
| the first | [1, s] | [1.00, s / (1 + 0.99 s)] |
| nothing, s = 0 | [0, 0] | [0, 0], the meeting is ignored |

A meeting that passed 10% of its checks and one that passed 90% get the same weights.
Training is then close to "imitate your own strategies from any meeting that passed at
least one check". The same is true in the paper, but there 10 or so strategies per
trajectory give the PRM room to separate good turns from bad. Expect the trained
strategist to land close to the untrained one. Step 3 will report both on valid.
Decision E8 offers a one-line variant that keeps between-meeting differences.

**F5. In the paper, round-1 strategies are written by GPT-4-Turbo.** So the reported gain
of "RL" over the untrained Llama3 strategist includes learning from a stronger model's
strategies. With the same model writing and learning, that source of gain is absent.

**F6. Full fine-tuning is in the config, not in the paper.** For an 8B model I estimate
roughly 70 GB of GPU memory for training (weights, gradients and two optimiser states in
bf16, with gradient checkpointing). Not measured.

**F7. The paper keeps the final checkpoint.** In the old port's archived run, training made
the strategist worse (unique strategies 96.5% → 37.0%). The new step 3 measures the
untrained and the trained strategist on valid and writes a warning if training hurt.

**F8. The old port selected on the test split** (change 8 above).

**F9. "Self-contained" contradicts a rule in `new_baselines/README.md`** ("do not copy
anything under `common/`"). The README will be updated when this is built. The cost is
that a later fix to the meeting rules has to be made in two places. The parity check in
`selftest.py` catches a mismatch.

---

## The four commands (as planned)

Run from `new_baselines/epo/`.

```bash
python selftest.py
python smoke_test.py
```

```bash
python step1_collect.py --llm Qwen/Qwen3-8B --strategist Qwen/Qwen3-8B --rollouts 2 --strategy_temperature 0.7 --temperature 0.8 --top_p 0.95 --top_k 20 --seed 1
```

```bash
python step2_rewards.py --prm Qwen/Qwen3-8B --prm_temperature 0.7 --gamma 0.99 --advantage_norm trajectory --seed 1
```

```bash
python step3_train.py --strategist Qwen/Qwen3-8B --tuning full --lr 1e-6 --epochs 3 --batch_size 32 --warmup_ratio 0.03 --scheduler cosine --cutoff_len 4096 --seed 1
```

```bash
python step4_evaluate.py --llm Qwen/Qwen3-8B --policy rl --split test --seed 1
```

Step 4 rows: `--policy rl` (trained strategist), `--policy base` (untrained strategist,
the paper's "w/o RL" row), `--policy none` (no strategist; must reproduce PPDPP's
`--policy none` protocol).

Another round: add `--round 2` to steps 1–3. Step 1 then collects with round 1's trained
strategist.

**Saved per run**, under `epo/runs/<step>/<run_name>/`: `config.json`, `log.txt`,
`results.json`, `conversations.json` (every meeting turn by turn, with the strategy given
at each chair turn and the raw model output), plus:

| step | extra files |
|---|---|
| 1 | `trajectories.json`, `score_distribution.png`, `strategy_lengths.png` |
| 2 | `rl_data.json` (the training set, in the authors' format), `prm_verdicts.json` (raw judge replies, parse failures), `advantages.png`, `critical_by_turn.png` |
| 3 | `strategist/` (checkpoint), `train_log.json`, `loss.png`, `lr.png`, `valid_before_after.png`, `valid_conversations.json`, strategy diversity before/after |
| 4 | `paper_table.txt`, `by_domain.png`, `by_participants.png`, `strategies.json` (every strategy written, for quoting in the paper) |

---

## Decisions

Each has a default, so "implement it" is enough. Tell me the ones to change.

| | decision | default | alternative |
|---|---|---|---|
| **E1** | tuning | **full fine-tuning**, as the authors. Needs about 70 GB for training (my estimate) | `--tuning lora` (r 16, α 32, lr 1e-5; the lr is an untested choice, since 1e-6 barely moves an adapter). **Which GPUs will this run on?** |
| **E2** | score used in training | **verifier pass rate on train scenarios** (what the paper does: the benchmark's own score) | an LLM critic as in PPDPP |
| **E3** | PRM model | **the shared local model** (no API, no cost) | a stronger API model, as the paper's GPT-4o |
| **E4** | who writes round-1 strategies | **the untrained strategist** | a stronger API model, as the paper's GPT-4-Turbo. This turns round 1 into distillation |
| **E5** | strategy on the settlement turn | **yes** (2–3 strategies per meeting) | free turns only (1–2 per meeting; with 1, every weight is exactly 1) |
| **E6** | rounds | **1** for the main row | 2–3 rounds as an extra row |
| **E7** | meetings collected per train scenario | **2** (1350 meetings, about 127 optimiser steps) | 4 (2700 meetings, about 253 steps; the paper has about 459) |
| **E8** | advantage normalisation | **within the meeting**, as the authors | `--advantage_norm dataset`: divide by the largest return in the whole set, which keeps between-meeting differences. A labelled ablation, not EPO |

## Implementation order once approved

1. The self-contained environment (`data`, `verifier`, `meeting`, `prompts`, `llm`,
   `metrics`, `runlog`), then `selftest.py` with the parity check against `common/`.
2. `prompts.py` strategist and PRM prompts; `rewards.py` with unit checks against the
   authors' `preprocessing.py` on hand-made cases.
3. `step1_collect.py`, `step2_rewards.py`.
4. `strategist.py` and `step3_train.py`: the reward-weighted loss, checked on a tiny
   random model against a slow reference implementation.
5. `step4_evaluate.py`, `smoke_test.py`, `README.md`.
6. Report every anomaly found on the way, as for PPDPP.
