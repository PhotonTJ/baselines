# SOTOPIA-Ω on the new CSA dataset: plan

> Written for the previous version of the dataset (commit `448233552979`: train 675, test 380).
> The code now uses `data_new.zip` (train 720, valid 45, test 335). Dataset facts, counts and
> costs below are the old ones; the current ones are in `README.md`.
> A turn may now reveal one fact (`--max_reveals_per_turn 1`), as in the main environment.

> Changed later (O2): the expert is a local Qwen3.5-9B, not Qwen3-235B through an API.

> **Status: implemented.** The user chose the ALTERNATIVE column of the decisions table for
> O1-O14 and one seed for O15; the first column is kept as a switch for each row. This file
> is the plan as it was written before the code: its layout, command lines, file names and
> cost figures are the plan's, not the build's. [README.md](README.md) has the commands,
> the outputs and what was found while building (in particular: with O4 and O6 as chosen,
> only 19 % of spoken turns can be injected, and 41 % of train meetings not at all).

SOTOPIA-Ω: Zhang et al., ACL 2025, arXiv 2502.15538. Code: `WYRipple/SOTOPIA-Omega`.
A data-synthesis method followed by supervised fine-tuning. **No reinforcement learning.**

Sources read for this plan:

- the paper: method (§4), experiment settings, variants (§9.1, §C.3), training (§A.4),
  thresholds and filter (§C.2), the diversity metric (§B.4);
- the authors' code: `dynamic_dialog_generate.py` (generation loop, step rating, filter,
  training-example builder), the nine prompt files, `train_qwen2.5_7b.sh`, `run.sh`;
- the old implementation, `CSA/baselines/sotopia_omega/`, and its 380-scenario results;
- this project's `eto/` (training code, meeting rules) and `sotopia_tom/` (the
  instruction slot for hidden scaffolds, judge-free information metrics, `compare.py`).

Dataset: `anusa-saha/Coevolving_Social_Agents_Pipeline/new_dataset`, commit
`448233552979`, 1100 scenarios, same files and split as the other baselines.

## What SOTOPIA-Ω is, in one paragraph

A strong expert model (Qwen2.5-72B) plays two-party SOTOPIA tasks against itself. The
first six turns are plain. From then on, before every action, the expert **rates the
dialogue** (current goal completion `goal_c`, predicted final goal completion `goal_p`,
each 0–10, plus a stop flag) and the rating picks one of three strategies for the next
action: **NSC** (plain prompt), **SSI** (one extra sentence: attend to the conflict and work
to resolve it) or **NSI** (a slow four-step negotiation workflow: assess my resources,
guess the other's, draft a proposal, present / revise / confirm; drafts are rewritten into
the character's voice). Once NSI starts it runs to the end. A dialogue whose final `goal_c`
is below a bar is regenerated, up to 4 attempts, and the best is kept. Every action then
becomes a training example **(plain prompt → action)**: the strategy text is never in the
prompt, so the student learns the injected behaviour from the ordinary prompt. Students
(7–8B) are trained with LoRA and play with the plain prompt and no scaffold.

## Proposed layout

`sotopia_omega/` is self-contained like `eto/`: own copy of the data, split, meeting
rules, verifier, metrics, with the parity self-test against `common/`.

```
sotopia_omega/
  data/  data.py verifier.py meeting.py metrics.py runlog.py llm.py mock_llm.py prompts.py
  paper.py             the authors' prompts, stored verbatim (rating, SSI sentence, NSI steps)
  omega_prompts.py     adapted texts + the list of edits; fails if an edit does not apply
  rating.py            step rating: prompt, 3 samples, parse, average, threshold function
  strategy.py          NSC / SSI / NSI; the hidden slow-workflow calls
  generate.py          one meeting with dynamic injection; attempts; the filter
  corpus.py            meeting → (plain prompt → action) examples; leak check
  training.py          LoRA fine-tuning (from eto/), loss logging
  info_metrics.py compare.py config.py episode.py evaluate.py
  step1_generate.py    STEP 1  expert self-play with dynamic injection → corpus
  step2_train.py       STEP 2  LoRA fine-tuning on the corpus
  step3_validate.py    STEP 3  every checkpoint on valid, plain prompt
  step4_evaluate.py    STEP 4  one row on the full test set
  selftest.py  smoke_test.py  README.md  requirements.txt
```

Steps 1, 3 and 4 run on this laptop with the scripted model. Step 2 is PyTorch and can only
be tested on the training machine (`smoke_test.py`), as with EPO and ETO.

---

## 1. Changes to the dataset (what matters for SOTOPIA-Ω)

Measured on the split.

| | SOTOPIA (paper) / old CSA data | new CSA dataset | consequence |
|---|---|---|---|
| parties | 2, opposed goals | **5, 6 or 7**, one shared decision | "negotiation" has no object; the conflict is that each participant holds facts back until a hidden condition is met |
| turns | up to 20, alternating | 7–12; the chair acts at **slot 0, slot n, and the settlement** | the paper's "six plain turns, then rate before every action" cannot be copied (O4, finding F1) |
| chair actions | – | train: 2 in 280 scenarios, 3 in 395 (same share in valid and test) | in **41 %** of scenarios the chair's only spoken turn is the opening |
| how a fact reaches the record | free text | explicit `reveal` ids, gated by each fact's trigger | progress is exact: required facts on the record ÷ required facts |
| success | GPT-4 judge, 0–10 | deterministic verifier on the settlement | the filter can use an exact score instead of the expert's self-rating (O7) |
| training scenarios | 410 scenarios, several character pairs each | 675 scenarios, fixed participants | chair-only corpus is about 1,745 examples (finding F4) |
| distractors | – | 5.3 per scenario | "reveal more" is not free: distractors on the record are counted |

## 2. Changes to the older implementation

| | old (`CSA/baselines/sotopia_omega/`) | planned |
|---|---|---|
| deadlock signal | a computable stall rule (decisive facts flat for 1 chair turn) | the paper's **step rating** by the expert, with its threshold function (O3); the exact signal is logged beside it |
| strategies | two: fast, slow | the paper's three: NSC, SSI, NSI |
| slow workflow | own 4-stage elicitation scaffold | the paper's four NSI steps, re-pointed at pooling facts, with the edits listed (O5) |
| prompts | written for the old build | the authors' prompt files stored verbatim; adapted text = stored text + named edits, checked by the self-test |
| filter | 6 rollouts per scenario, top 2 by verifier score | the paper's loop: regenerate up to 4 times, keep the accepted one or the best (O7, O8) |
| corpus | spoken chair turns only | every action of the trained role, settlement included (O9) |
| training | LoRA r16 α32, lr 1e-4, max_len 1536 | the paper's: r8 α16, lr 5e-5, 3 epochs, batch 32, cosine, cutoff 4096 (O10) |
| control row | none | **Raw**: same pipeline, no injection (O12, finding F5) |
| evaluation | greedy, Qwen2.5-7B; disclosure by word overlap | shared sampled decoding, Qwen3-8B; explicit reveals |
| adversarial "withholding advisor" variant | present | dropped (project invention, not in the paper) |
| dependencies | imported the old environment | self-contained folder |

## 3. Why this is faithful

- **The pipeline is the paper's, stage by stage**: self-play by the expert → step rating →
  threshold function (7.5 / 8.5) → NSC / SSI / NSI → NSI does not revert → regenerate up to
  4 times → keep accepted or best → (plain prompt → action) examples → LoRA → student plays
  with the plain prompt.
- **The strategy text never reaches the student.** Each training prompt is, byte for byte,
  the shared prompt the untrained model gets at test time. The self-test checks this on
  every example, so the untrained row and the student row differ only in the weights.
- **Prompts are the authors'**, stored verbatim, with a listed set of edits (two named
  agents → the meeting; "social goal" → the objective sentence used in `sotopia_tom/`;
  `leave` and the stop flag removed; negotiation terms mapped as in O5).
- **Hidden reasoning stays hidden**, as in the paper: the rating and the NSI steps are side
  calls whose text never enters the record; only the final action does.
- **No hidden material in any call.** The rating and the NSI steps see what the acting
  participant sees: no triggers, motives, checks or other participants' unrevealed facts.
  The answer key is used in one place only, the filter, on training scenarios (as ETO's
  success label is).
- **Training settings and the three-strategy rule follow the released code** where paper
  and code disagree; each disagreement is listed in finding F6.

## 4. Is it ideal SOTOPIA-Ω, with only the dataset changed?

No, and the README must say so.

| paper | here | why |
|---|---|---|
| a 72B expert teaches a 7–8B student | expert = the student's base model (O2) | every other baseline uses only Qwen3-8B; a larger expert would add plain distillation to the row |
| both agents injected and trained | the chair only (O1) | the advisors are the fixed environment of the other baselines |
| six plain turns, then a rating before every action | a rating before each chair action; 1–3 per meeting (O4) | the chair acts 2–3 times |
| NSI unfolds over six or more turns of two agents | the four steps run as hidden calls before **one** action | there are not six turns to spread them over |
| negotiation over resources | eliciting facts held by others | no opposed goals in CSA |
| filter on the expert's own final rating | the verifier (O7) | an exact score exists; the self-rating is kept as a switch |
| stop flag → `leave` | dropped | the meeting's length is fixed |
| GPT-4 judge (Goal, Overall), S-IF (S_div, S_rel) | pass rate, solved, content, provenance; judge-free information metrics (O14) | shared scoring; S_div needs several actions per agent, the chair has 1–2 |

Kept unchanged: three strategies, the threshold function, no reverting from NSI, the
regeneration loop, plain-prompt training examples, LoRA SFT, plain-prompt evaluation.

---

## Findings so far (before any code)

**About this task**

- **F1. The opening is the chair's most important turn, and the paper's rule would leave it
  plain.** Every advisor speaks once between the opening and the chair's next action, and in
  41 % of scenarios there is no next spoken action at all. With the paper's warm-up, those
  meetings would get no injection in any spoken turn. Rating from the opening gives
  `goal_c` ≈ 0 on an empty meeting, so the threshold function selects NSI unless the expert
  predicts an easy meeting (`goal_p` ≥ 8.5 → SSI). Recommended default: rate from the
  opening (O4).
- **F2. The thresholds were set from GPT-4's SOTOPIA scores** (§C.2) for a 72B rater. An 8B
  model's 0–10 self-rating may not be calibrated, and with 1–3 decision points the "dynamic"
  choice can collapse to always-NSI. Step 1 must save the rating distribution, the strategy
  mix, and the rating against the exact progress (required facts on the record) and against
  the verifier's result.
- **F3. Without a control, a gain cannot be attributed to the injection.** The filter keeps
  successful meetings, so a student trained on plain, filtered self-play may gain as much.
  The **Raw** row (same filter, no injection) is needed in the main table, not as an
  optional ablation.
- **F4. The corpus is small.** One accepted meeting per scenario, chair only: about 1,745
  examples, 55 optimiser steps per epoch at batch 32, 164 in total at lr 5e-5 with rank 8.
  The released script's `--warmup_steps 60` would be 37 % of training. The plan uses the
  warm-up ratio (0.03) and saves train and validation loss; if the loss is still falling at
  the end, O8 or O10 is the first thing to change. With every participant trained (O1), the
  corpus is about 5,900 examples.
- **F5. On the old data nothing moved**: untrained 0.472, student 0.483, scaffold left on
  at test time 0.475 (All, 380 scenarios, Qwen3-8B). The scaffold itself did not help the
  old chair, so the student had nothing to clone. Expect small gaps; compare paired, scenario
  by scenario, on the same seed (`compare.py`).

**Paper against the released code**

- **F6.** (a) Step rating: 5 samples in the paper, 3 in the code. (b) Filter bar: the paper
  says 8.0 when NSI was used and 8.5 otherwise; the code applies 8.5 when NSI was used and
  8.0 otherwise, and its log messages are swapped too. (c) The code also rejects a dialogue
  that does not end in `leave`. (d) Every attempt is appended to the output file; the step
  that keeps only the accepted or best attempt is not in the release. (e) SSI needs
  `goal_p > 8.5` in the code, `≥ 8.5` in the paper. (f) The paper uses the final checkpoint;
  the script passes `--load_best_model_at_end`. (g) The script sets both `--warmup_steps 60`
  and `--warmup_ratio 0.03`. (h) `run.sh` serves a model named "Qwen25-7B-Instruct" while
  the generator calls "Qwen25-72B-Instruct". (i) The paper does not state the corpus size.
  Planned: 3 samples (code), the paper's bars if the self-rating filter is chosen, `≥ 8.5`,
  the final checkpoint with every epoch shown on valid, warm-up ratio.
- **F7. A random 10 % validation split** (the script's `--val_size 0.1`) puts actions of the
  same meeting on both sides. Planned: validation examples come from meetings on the 45
  valid scenarios (O11).

**Carried over**

- **F8.** Advisors' reveals are sampled at 0.8, so one chair turn can succeed or fail by
  luck; the filter partly selects lucky meetings. The Raw row has the same bias, so the
  Raw-versus-Ω contrast is still clean.
- **F9.** With every participant injected (O1 alternative), the reveal rule still holds: a
  fact may be revealed only when its condition is met. The slow workflow can improve how an
  advisor judges its conditions, not override them. Distractors revealed are reported.

---

## The four commands (as planned)

Run from inside `sotopia_omega/`. Every value shown would be the default.

**1. Generate the corpus** (train 675 + valid 45 scenarios)

```bash
python step1_generate.py --expert_llm Qwen/Qwen3-8B --corpus dsi --splits train valid --who chair --rate_from opening --signal rating --rating_samples 3 --goal_c 7.5 --goal_p 8.5 --rating_max_tokens 384 --nsi_step_max_tokens 256 --filter verifier --max_attempts 4 --keep best --temperature 0.8 --top_p 0.95 --top_k 20 --seed 1
```

- `--corpus dsi | raw | nsi | ssi` (dynamic / no injection / always NSI / always SSI);
- saves `corpus_train.jsonl`, `corpus_valid.jsonl`, `conversations.json` (**every attempt**:
  each turn, each rating sample, the strategy chosen, each hidden step's prompt and output,
  the settlement, each check's result, accepted or not), `results.json` (acceptance rate,
  attempts used, strategy mix, pass rate by strategy), and `strategy_mix.png`,
  `rating_hist.png`, `rating_vs_progress.png`, `rating_vs_verifier.png`, `attempts.png`,
  `pass_by_strategy.png`.

**2. Train the student**

```bash
python step2_train.py --corpus runs/step1_generate/dsi --llm Qwen/Qwen3-8B --tuning lora --lora_r 8 --lora_alpha 16 --lora_dropout 0.0 --lora_targets all --lr 5e-5 --epochs 3 --batch_size 4 --grad_accum 8 --scheduler cosine --warmup_ratio 0.03 --max_len 4096 --save_every epoch --seed 1
```

- effective batch 32 as in the paper;
- saves `train_log.json` (loss, learning rate, gradient norm per step; validation loss per
  epoch), `loss.png`, `lr.png`, `token_lengths.png`, `truncated.json` (examples cut at
  `max_len`), one adapter per epoch.

**3. Validate every checkpoint** (45 valid scenarios, plain prompt, no scaffold)

```bash
python step3_validate.py --adapters runs/step2_train/dsi --checkpoints all --llm Qwen/Qwen3-8B --split valid --temperature 0.8 --top_p 0.95 --top_k 20 --chair_max_tokens 96 --settle_max_tokens 768 --seed 1
```

- also runs the untrained model on the same seed;
- saves per checkpoint `results.json`, `conversations.json`; and `valid_by_epoch.png`,
  `valid_table.txt`, `format_problems.json` (unparseable settlements, over-long turns).

**4. The full test set** (380 meetings = 180 seen + 200 unseen)

```bash
python step4_evaluate.py --arm student --adapter runs/step2_train/dsi/epoch3 --llm Qwen/Qwen3-8B --split test --seed 1
```

- `--arm untrained | student | teacher` (`teacher` = the untrained model with dynamic
  injection left on at test time: a reference row with extra calls, not the method);
- saves `results.json`, `conversations.json`, `paper_table.txt`, `info_metrics.json`,
  `by_domain.png`, `by_participants.png`, `coverage_by_turn.png`.

Rows for the paper: untrained · Raw student · **Ω student** · teacher (reference).
`compare.py` gives the paired table across runs.

Cost of step 1 (chair only, worst case every scenario uses 4 attempts): 720 scenarios × 4
meetings × about 9 meeting calls, plus up to 3 ratings and 9 hidden step calls per
meeting: about 60,000 calls. Raw is about 25,000. Needs a served model or batching.

---

## Decisions

| | decision | default (recommended) | alternative |
|---|---|---|---|
| **O1** | who is injected and trained | the chair only, as in PPDPP, EPO, ETO | every participant, as in the paper (and as chosen for Sotopia-ToM); changes the advisors, so the row is not comparable with the others; corpus 5,900 examples, about 3× the hidden calls |
| **O2** | the expert | `Qwen/Qwen3-8B`, the student's base | a larger expert through an API or a served model, as in the paper; Raw must then use the same expert |
| **O3** | what chooses the strategy | the paper's step rating by the expert: 3 samples averaged, thresholds 7.5 / 8.5 | the exact signal: share of required facts on the record (no calls, no noise; uses the answer key during generation) |
| **O4** | when the rating starts | at the chair's opening (finding F1) | after round one: the paper's warm-up (5–7 plain turns here, 6 in the paper) |
| **O5** | the slow workflow | the paper's four steps as three hidden calls plus the action: (1) what the decision needs and what the record supports; (2) for each other participant, what they probably hold and what would make them bring it up; (3) draft the move; (4) say it in one or two sentences, or settle | one combined hidden call (a third of the cost; less like the paper) |
| **O6** | at the settlement | rated and injected like any other chair action | spoken turns only; the settlement is always plain |
| **O7** | the filter | the verifier: accept if solved; otherwise retry, and after 4 attempts keep the best by pass rate | the paper's: the expert's final `goal_c` ≥ 8.0 if NSI was used, ≥ 8.5 otherwise |
| **O8** | meetings kept per scenario | 1: the accepted one or the best, as in the paper | always run 4 and keep every one that passes (at least the best); more data, more cost on easy scenarios |
| **O9** | what enters the corpus | every action of the trained role, settlement included | spoken turns only (old build) |
| **O10** | training settings | the paper's: r8 α16, all linear layers, lr 5e-5, 3 epochs, batch 32, cosine, cutoff 4096 | this project's ETO settings: r16 α32, dropout 0.05, its learning rate |
| **O11** | validation examples and checkpoint | meetings on the valid scenarios; final checkpoint, as in the paper's text | random 10 % of examples and best validation loss, as in the script |
| **O12** | rows | untrained, Raw, Ω, teacher | also always-NSI and always-SSI (two more corpora, two more trainings) |
| **O13** | decoding | the shared sampled settings for expert, rating, hidden steps and student | expert at the paper's temperature 1.0; student greedy |
| **O14** | extra metrics | the judge-free information metrics from `sotopia_tom/` (required facts brought out, when, distractors) | also S_div over all turns of a meeting (needs `sentence-transformers`); S_rel is not planned (needs a judge) |
| **O15** | seeds | 1, paired comparison | 3 per row (3× the test cost; generation and training once) |

Shared settings, unchanged and still unconfirmed: the split, `Qwen/Qwen3-8B`, the turn
protocol, no limit on reveals per turn.

## Implementation order once approved

1. Copy the environment and training code from `eto/`, the instruction slot, information
   metrics and `compare.py` from `sotopia_tom/`; parity self-test.
2. `paper.py`, `omega_prompts.py`: authors' prompts verbatim, adapted texts, edit check.
3. `rating.py`, `strategy.py`, `generate.py` with the scripted model; self-tests: threshold
   function on a grid, NSI does not revert, nothing hidden in any call, the filter loop.
4. `corpus.py`: examples equal the shared plain prompt; no strategy text; split by scenario.
5. `training.py`, the four steps, the smoke test, the README.
