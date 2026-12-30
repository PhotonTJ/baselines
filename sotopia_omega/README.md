# SOTOPIA-Ω on the new CSA dataset

SOTOPIA-Ω: Zhang et al., ACL 2025, arXiv 2502.15538; code `WYRipple/SOTOPIA-Omega`.
A **data-synthesis** method followed by supervised fine-tuning. No reinforcement learning.

An expert model plays the train scenarios against itself. Before an action it may be given
one of three strategies (nothing, one extra sentence, or a hidden slow-thinking workflow),
chosen by a rule on two progress scores. Meetings that pass a filter become training
examples **(plain prompt → action)**: the strategy text is never in the prompt, so a small
student trained on them is meant to show the injected behaviour from the ordinary prompt.
At test time the student gets the shared prompts and nothing else.

This folder is self-contained: its own copy of the data, split, meeting rules, verifier and
metrics. It imports nothing from the other baseline folders.

**Status.** Everything here has been run with a scripted model only (`selftest.py`: 30 of 30
checks; `smoke_test.py`: all four steps, every corpus, the switches, the comparison). **No
real model has been run.** The PyTorch code of step 2 has run on a small random model only.
Run `python smoke_test.py` on the training machine first.

Settings: the user chose the **alternative** column of the plan ([PLAN.md](PLAN.md)) for
O1–O14, and one seed for O15. The plan's first column is kept as a switch for each row.
Several of those choices move this build away from the paper; they are listed under
[What to know before trusting a number](#what-to-know-before-trusting-a-number).

---

## Setup

```bash
pip install -r requirements.txt
python selftest.py       # ~3 minutes, no GPU, no network: must end "30 of 30 checks passed"
python smoke_test.py     # ~1 minute with the scripted student; longer with --llm tiny
```

**The expert** is a local `Qwen/Qwen3.5-9B`; no API is called. `python download_models.py` in
the folder above puts it in `MODELS_DIR` (default `/workspace/models`). It needs transformers
5.6 or newer, or vLLM (`requirements-vllm.txt` of the folder above).

32 meetings are played at once and their replies generated in batches (`--workers`, and the
environment variable `GEN_BATCH`); with vLLM 128, see the README of the folder above.

---

## The four commands

Run from inside `sotopia_omega/`. Every value shown is the default; a bare
`python stepN_....py` does the same thing.

**1. Generate a corpus** (the expert, 720 train scenarios; about 26,900–30,800 calls)

```bash
python step1_generate.py --corpus dsi --expert_llm Qwen/Qwen3.5-9B --who all --rate_from round1 --signal exact --nsi_calls 1 --nsi_max_tokens 384 --goal_c 7.5 --goal_c_high 8.5 --goal_p 8.5 --filter rating --rating_samples 3 --rating_max_tokens 512 --accept_with_nsi 8.0 --accept_without_nsi 8.5 --max_attempts 4 --keep passing --corpus_actions spoken --expert_temperature 1.0 --expert_top_p 0.95 --expert_top_k 0 --advisor_max_tokens 160 --chair_max_tokens 96 --settle_max_tokens 768 --split train --seed 1 --workers 8
```

`--corpus dsi` dynamic strategy injection (the method) · `raw` no injection, same loop and
filter (the control) · `nsi` the slow workflow at every eligible action · `ssi` the one
sentence at every eligible action. The run is named after the corpus. Add `--dry_run` to
print the number of calls and stop. An interrupted run continues where it stopped.

**2. Train the student** (GPU)

```bash
python step2_train.py --corpus_run dsi --llm Qwen/Qwen3-8B --lora_r 16 --lora_alpha 32 --lora_dropout 0.05 --lr 1e-4 --epochs 3 --batch_size 32 --scheduler cosine --warmup_ratio 0.03 --cutoff_len 4096 --max_grad_norm 1.0 --weight_decay 0.0 --val_split random --val_size 0.1 --checkpoint best_loss --seed 1
```

**3. Validate every checkpoint** (45 valid scenarios, plain prompts, next to the untrained model)

```bash
python step3_validate.py --train_run dsi --checkpoints all --split valid --student_temperature 0 --temperature 0.8 --top_p 0.95 --top_k 20 --advisor_max_tokens 160 --chair_max_tokens 96 --settle_max_tokens 768 --sdiv auto --sdiv_alpha 10 --seed 1
```

**4. The full test set** (335 meetings = 135 seen + 200 unseen), one row per run

```bash
python step4_evaluate.py --arm student --train_run dsi --split test --student_temperature 0 --temperature 0.8 --top_p 0.95 --top_k 20 --advisor_max_tokens 160 --chair_max_tokens 96 --settle_max_tokens 768 --sdiv auto --sdiv_alpha 10 --seed 1
```

### The whole table

| row | commands |
|---|---|
| Untrained | `python step4_evaluate.py --arm untrained` |
| Raw (control) | `step1 --corpus raw` → `step2 --corpus_run raw` → `step3 --train_run raw` → `step4 --train_run raw` |
| **SOTOPIA-Ω** | the same four with `dsi` |
| always-NSI, always-SSI | the same four with `nsi`, `ssi` |
| Teacher (reference) | `python step4_evaluate.py --arm teacher --corpus dsi` (Qwen3.5-9B on the test set) |

```bash
python compare.py --runs untrained student_raw student_dsi student_nsi student_ssi --baseline untrained
```

compares the rows scenario by scenario (mean paired difference, bootstrap interval, sign
test). Use `--baseline student_raw` for what the injection adds over filtered self-play.

---

## What each step saves

Everything is under `runs/<step>/<run_name>/`, with `config.json` (every setting, the
dataset's name and sha256, the split's checksum) and `log.txt`.

| step | files |
|---|---|
| 1 | `corpus.jsonl` (the examples) · `conversations.json` (**every attempt** of every scenario, turn by turn: the two scores at each decision, the strategy and why, each hidden thinking reply, the final rating's replies, passed / kept, every check of the verifier) · `kept_meetings.json` · `results.json` (acceptance, attempts, strategy mix, filter against verifier, scores of all and kept meetings, corpus counts, token usage) · `strategy_mix.png` `attempts.png` `filter_agreement.png` `pass_by_strategy.png` `filter_vs_verifier.png` `signal_at_decisions.png` |
| 2 | `student/` (the adapter step 4 uses) · `checkpoints/epoch1…`, `best`, `final` · `train_log.json` (loss, gradient norm, learning rate per step) · `eval_log.json` (held-out loss before training and per epoch) · `held_out_examples.json` · `conversations.json` (`--probe_meetings`, default 10, valid meetings played by the student before training and with `student/` after it; scored under `probes` in `results.json`) · `results.json` · `loss.png` `lr.png` `grad_norm.png` `token_lengths.png` `probes.png` |
| 3 | `results.json` · `conversations.json` · `turns.json` (each spoken turn next to its meeting's score, for quoting) · `valid_table.txt` `paper_table.txt` `info_metrics.json` · `valid_by_epoch.png` `rows.png` `info_metrics.png` `coverage_by_turn.png` `by_domain_<row>.png` `by_participants_<row>.png` |
| 4 | `results.json` (Pass Rate, Solved, Content, Prov., Turns: total, seen, unseen, per domain, per number of participants; information metrics; S_div; format problems) · `conversations.json` · `turns.json` · `paper_table.txt` · `info_metrics.json` · plots as step 3 |
| compare | `comparison.json` `comparison.txt` `comparison.png` |

Each step prints its warnings at the end and stores them in `results.json`.

---

## What to know before trusting a number

These follow from the chosen settings or were found while building. The first three change
what the row means.

1. **Most of a meeting cannot be injected.** With `--rate_from round1` (O4) and the
   settlement left plain (O6), a strategy can be given only to turns after every
   participant has spoken once. On the train split that is **973 of the 5,289 spoken
   turns (18 %)**: 418 chair turns and 555 turns of the others. **302 of the 720 scenarios
   (42 %) have no such turn**: there a `dsi`, `nsi` or `ssi` meeting is played exactly like
   a `raw` one (checked by the self-test). So the Ω corpus and the Raw corpus differ in
   fewer than one example in five, and any gap between their students has to come from
   those. `--rate_from opening --inject_settlement` makes every action eligible.
2. **The strategy is chosen from the answer key.** `--signal exact` (O3) computes the two
   scores from the needed facts on the record. No participant sees them, but the choice of
   strategy during generation uses information the paper's expert did not have. It also
   means the **teacher row is not a fair method row**. `--signal rating` is the paper's:
   the expert rates the public record.
3. **The student plays every participant** (O1), decoded greedily (O13). The row is
   therefore not comparable with PPDPP and EPO, which change the chair only and sample
   every turn at 0.8, and a test meeting is deterministic. `--who chair` and
   `--student_temperature -1` give the comparable setting; the untrained row must be run
   with the same two values.
4. **The expert is hardly larger than the student** (O2): 9B against 8B, where the paper has
   72B against 7–8B. Expect a weaker corpus than the paper's. The student also copies another model.
   The Raw row has the same expert, so Raw against Ω is still a clean contrast; untrained
   against Ω is not a test of strategy injection.
5. **The filter is the expert's own rating** (O7). It is never shown the answer key. Step 1
   reports how it agrees with the verifier (`filter_agreement.png`, `filter_vs_verifier.png`)
   and warns when it passes more than 95 % or fewer than 5 % of attempts. With
   `--keep passing` (O8) a generous rater keeps four meetings per scenario: the corpus is
   between about 5,300 examples (one kept per scenario) and 21,200 (four).
6. **`goal_p` under the exact signal is this project's formula, not the paper's.** It
   projects the share of needed facts on the record over the turns the others still have:
   `goal_p = 10 · min(1, share · turns_total / turns_done)`; `goal_c = 10 · share`. The
   thresholds 7.5 / 8.5 are the paper's and were set from GPT-4 scores on SOTOPIA.
7. **The slow workflow is rewritten, not edited.** The paper's NSI is a four-step
   negotiation over resources between two agents across six or more turns. Here it is
   hidden thinking before **one** action: (1) what the decision needs and what the record
   supports, (2) what the others probably hold / whether my own facts' conditions are met,
   (3) a draft; the draft is then given to the speaker with the paper's style sentence. The
   rating prompt, the SSI sentence and the style sentence **are** the authors' text plus 24
   listed edits (`omega_prompts.EDITS`), each checked to apply exactly once.
8. **A random 10 % held-out split** (O11) puts turns of one meeting on both sides, so the
   held-out loss is optimistic and `--checkpoint best_loss` picks on it. Step 2 warns with
   the number of shared scenarios; step 3 shows every epoch on valid. `--val_split scenario`
   holds out whole scenarios.
9. **Training examples are the action as the meeting recorded it.** A participant's reply is
   re-serialised with only the reveals the meeting accepted, so the student is not taught
   to name facts it may not reveal. Replies that were not valid JSON are counted
   (`from_replies_that_were_not_valid_json`).
10. **A server that ignores `n`** turns each rating into 3 requests instead of 1; the
    `--dry_run` estimate counts a rating as one call.
11. **S_div** needs `sentence-transformers` (all-MiniLM-L6-v2, as in the paper). Without it
    `--sdiv auto` leaves the column out and says so; `--sdiv bow` is a word-overlap
    stand-in, not comparable with the paper's numbers. S_rel needs a judge and is not
    computed.

---

## 1. Changes to the dataset (what matters here)

| | SOTOPIA (paper) / old CSA data | new CSA dataset | consequence |
|---|---|---|---|
| parties | 2, opposed goals | 5, 6 or 7, one shared decision | "negotiation" has no object; the conflict is that each participant holds facts back until a hidden condition is met |
| turns | up to 20, alternating | 7–12: the chair opens, each other speaks once, the chair may speak once more, 1–3 more turns, the settlement | the paper's "six plain turns, then rate before every action" leaves few actions (item 1 above) |
| how a fact reaches the record | free text | explicit `reveal` ids, gated by each fact's trigger | progress is exact: needed facts on the record ÷ needed facts |
| success | GPT-4 judge, 0–10 | deterministic verifier on the settlement | an exact filter exists (`--filter verifier`) |
| training scenarios | 410, several character pairs each | 720, fixed participants | corpus size is set by attempts kept, not by pairings |
| distractors | – | about 5 per scenario | revealing more is not free; distractors on the record are reported |

Dataset: `data_new.zip` (three files, checked by sha256).
Split: train 720 / valid 45 / test_seen 135 / test_unseen 200, the same file as every other
baseline (checksum checked).

## 2. Changes to the older implementation (`CSA/baselines/sotopia_omega/`)

| | old | now |
|---|---|---|
| strategies | two (fast, slow) | the paper's three: NSC, SSI, NSI, with its threshold function |
| what triggers them | a stall rule (decisive facts flat for one chair turn) | the two scores `goal_c`, `goal_p` and the paper's thresholds; exact (default) or rated by the expert |
| prompts | written for the old build | the authors' files stored verbatim in `paper_prompts/`; adapted text = stored text + named edits |
| filter | 6 rollouts, top 2 by verifier score | the paper's loop: up to 4 attempts, the paper's two bars on the final rating |
| who is trained | the chair | every participant (switch: the chair) |
| expert | the student's base model | a larger served model (switch: any model) |
| control | none | Raw: same expert, loop and filter, no injection |
| extra rows | – | always-NSI, always-SSI, teacher |
| evaluation | disclosure by word overlap | explicit reveals, the shared verifier, information metrics, S_div |
| "withholding advisor" variant | present | dropped (not in the paper) |
| dependencies | imported the old environment | self-contained |

## 3. Why it is faithful

- **The pipeline is the paper's, stage by stage:** expert self-play → two scores → threshold
  function (7.5 / 8.5) → NSC / SSI / NSI → NSI does not revert for the rest of the meeting →
  up to 4 attempts → filter on the final rating (8.0 when NSI was used, 8.5 otherwise) →
  (plain prompt → action) examples → LoRA fine-tuning → the student plays plain.
- **The strategy text never reaches the student.** Every training prompt is, word for word,
  the prompt a plain meeting sends at that turn; a corpus containing any strategy text is
  refused at load time.
- **Hidden reasoning stays hidden.** The rating and the thinking are side calls; nothing
  from them enters the record except the action.
- **No hidden material in any call.** A rating sees only what is public; a thinking call
  sees what its participant sees. Checked on all 1100 scenarios for facts, triggers,
  motives and the answer key.
- **A strategy only adds one instruction** to the shared prompt of the participant it was
  chosen for; taking it out gives back the shared prompt. For the others it ends with "This
  does not change when you may put one of your facts on the record."
- **A perfectly played meeting is still solved** in every mode and with every switch, on all
  1100 scenarios.
- **Raw mode is the plain meeting** of the other baselines, turn for turn, and the folder
  matches the shared `common/` package on split, scores, prompts and a scripted meeting.

## 4. Is it ideal SOTOPIA-Ω with only the dataset changed?

No.

| paper | here | switch back |
|---|---|---|
| 72B expert, 7–8B student | Qwen3.5-9B expert, 8B student | – (no larger local model is set up) |
| both agents injected and trained | every participant | – |
| six plain turns, then a rating before every action | one plain round (5–7 turns), then every spoken action; 18 % of spoken turns | `--rate_from opening` |
| the expert rates the dialogue | exact scores from the answer key | `--signal rating` |
| NSI over six or more turns, four steps | one hidden call before one action, three steps and the style sentence | `--nsi_calls 3` (three calls) |
| negotiation over resources | getting facts onto the record | none: the task has no opposed goals |
| stop flag → `leave` | dropped | none: the meeting's length is fixed |
| best attempt kept | every passing attempt kept | `--keep best` |
| every action is an example | spoken turns only | `--corpus_actions all` |
| LoRA r8 α16, lr 5e-5 | r16 α32, dropout 0.05, lr 1e-4 | `--lora_r 8 --lora_alpha 16 --lora_dropout 0 --lr 5e-5` |
| GPT-4 judge (Goal, Overall), S_div, S_rel | verifier scores, information metrics, S_div | – |

Unchanged: three strategies, the threshold function, no reverting from NSI, the
regeneration loop and its bars, plain-prompt examples, LoRA SFT, plain-prompt evaluation.

---

## The decisions

| | decision | chosen (default) | the plan's first column (switch) |
|---|---|---|---|
| O1 | who is injected and trained | every participant | `--who chair` |
| O2 | the expert | `Qwen/Qwen3.5-9B` | `--expert_llm Qwen/Qwen3-8B` |
| O3 | what chooses the strategy | exact scores | `--signal rating` |
| O4 | when injection starts | after round one | `--rate_from opening` |
| O5 | the slow workflow | one hidden call | `--nsi_calls 3` |
| O6 | the settlement | never injected | `--inject_settlement` |
| O7 | the filter | the expert's final rating, 8.0 / 8.5 | `--filter verifier` |
| O8 | meetings kept | all 4 attempts played, every passing one kept, else the best | `--keep best` |
| O9 | corpus | spoken turns | `--corpus_actions all` |
| O10 | training | r16 α32 dropout 0.05, lr 1e-4 | the flags in the table above |
| O11 | held-out data, checkpoint | random 10 %, lowest held-out loss | `--val_split scenario --checkpoint final` |
| O12 | rows | untrained, Raw, Ω, teacher, always-NSI, always-SSI | run fewer corpora |
| O13 | decoding | expert 1.0 / 0.95; student greedy | `--expert_temperature 0.8 --student_temperature -1` |
| O14 | extra metrics | information metrics and S_div | `--sdiv off` |
| O15 | seeds | 1 | `--seed` |

Still unconfirmed and shared with the other baselines: the split, `Qwen/Qwen3-8B` as the
student, the turn protocol, one reveal per turn.

## Where the paper and the released code disagree

| | paper | code | here |
|---|---|---|---|
| rating samples | 5 | 3 | 3 (`--rating_samples`) |
| filter bar | 8.0 with NSI, 8.5 without | swapped | the paper's (`--accept_with_nsi`, `--accept_without_nsi`) |
| extra filter condition | – | the dialogue must end in `leave` | not applicable |
| attempts kept | the accepted or the best | every attempt is appended | every passing one (O8) |
| SSI when `goal_c` ≤ 7.5 | `goal_p ≥ 8.5` | `> 8.5` | `≥ 8.5` |
| checkpoint | final | `--load_best_model_at_end` | best held-out loss (O11) |
| warm-up | – | both `--warmup_steps 60` and `--warmup_ratio 0.03` | ratio 0.03 |
| served model name | 72B | `run.sh` serves "Qwen25-7B-Instruct" | – |
| corpus size | not stated | – | reported in `results.json` |

---

## Cost

`python step1_generate.py --dry_run --corpus <name>` prints the number of calls. For the
720 train scenarios at the defaults: `raw` and `ssi` 26,916 calls; `dsi` and `nsi` between
26,916 and 30,808. From prompt lengths in the scripted run, one corpus is roughly 30 million
input tokens and up to 5 million output tokens; the four corpora of the full table are four
times that. All on your own GPU. Try `--limit 20` first and read the
time per scenario from its log.

The teacher row plays the 335 test scenarios once with the expert.

Training: about 150 optimiser steps an epoch for a 5,300-example corpus at batch 32, 595
for 21,200. Step 3 plays 45 meetings per checkpoint plus the untrained model; step 4 plays
335. With `--who all` the student generates every turn of a meeting (about 8 per meeting).

---

## Files

```
data/               the 1100 scenarios and split.json
data.py verifier.py oracle.py metrics.py runlog.py info_metrics.py prompts.py
meeting.py          the shared turn protocol, with one instruction slot per turn and a
                    model + temperature per participant
llm.py              local model, scripted model, and an unused client for served models
mock_llm.py         the scripted model used by the tests
paper_prompts/      the authors' prompt files, verbatim (checksums in selftest.py)
paper.py            loads them
omega_prompts.py    the adapted texts and the list of edits
rating.py           the two scores (exact, or rated by the expert) and the threshold function
strategy.py         NSC / SSI / NSI: which turns are eligible, the hidden thinking call
generate.py         one meeting; the filter; the regeneration loop
corpus.py           meeting -> (plain prompt -> action) examples; leak check; splits
student.py          the LoRA student (PyTorch + peft), the tiny and scripted stand-ins
training.py         the fine-tuning loop and its logs
sdiv.py             S_div
evaluate.py         playing a row, tables, plots
config.py           every command-line setting and its default
step1_generate.py step2_train.py step3_validate.py step4_evaluate.py compare.py
selftest.py smoke_test.py PLAN.md requirements.txt
```

## What has not been tested

- Any real model: how the expert follows the prompts, how often its replies parse, what the
  strategy mix and the filter's pass rate are. Step 1's warnings and plots are the first
  thing to read after a `--limit 20` run.
- `student.py` on a GPU or with Qwen3-8B. It has run on a small random model (CPU);
  `python smoke_test.py` repeats that and says "training code tested" at the end.
- Qwen3.5-9B itself. The loader and the batching were checked on a small random Qwen3.5 model.
