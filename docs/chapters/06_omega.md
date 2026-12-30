# 6. SOTOPIA-Ω

Zhang et al., ACL 2025, arXiv 2502.15538; code `WYRipple/SOTOPIA-Omega`. Folder:
`sotopia_omega/`. Run from inside it.

## 6.1 The method

A **data-synthesis** method followed by supervised fine-tuning. An expert model plays the train
scenarios against itself. Before some actions it is given a strategy, chosen by a rule on two
progress scores. Good meetings become training examples **(plain prompt → action)**. The strategy
text is never in the prompt, so a small student learns the behaviour without the injection.

```flow
run: 1 Generate :: Qwen3.5-9B expert, 4 attempts per scenario, filter
train: 2 Fine-tune :: LoRA on the plain prompts, 3 epochs
run: 3 Validate :: every epoch on the 45 valid scenarios
eval: 4 Test :: the student plays everyone, plain prompts
```

| strategy | what the expert gets |
|---|---|
| **NSC**, native | the shared prompt, nothing added |
| **SSI**, simple | one extra sentence: point to what is missing and to a way of getting it |
| **NSI**, slow thinking | one hidden call with three thinking steps ending in a draft, which it then says in its own voice |

## 6.2 Step 1 — generate a corpus

**Playing one meeting**

1. The expert (`Qwen/Qwen3.5-9B`, local) plays every participant at temperature 1.0.
2. An action is **eligible** for a strategy only after every participant has spoken once. The
   settlement is never eligible.
3. At an eligible action, compute two scores from the record (`rating.exact`):

<div class="eq">
share = needed facts on the record ÷ needed facts<br>
goal<sub>c</sub> = 10 · share &nbsp;(progress now)<br>
goal<sub>p</sub> = 10 · min(1, share · T<sub>others</sub> ÷ done<sub>others</sub>) &nbsp;(projected to the end)
</div>

<p class="small">T<sub>others</sub>: turns the non-chair participants get in this meeting.
done<sub>others</sub>: turns they have had.</p>

4. Apply the paper's threshold rule (`rating.choose`):

| condition | strategy |
|---|---|
| goal<sub>c</sub> ≤ 7.5 and goal<sub>p</sub> < 8.5 | NSI |
| goal<sub>c</sub> ≤ 7.5 and goal<sub>p</sub> ≥ 8.5, or 7.5 < goal<sub>c</sub> < 8.5 and goal<sub>p</sub> < 8.5 | SSI |
| anything else | NSC |

5. Once NSI has been chosen, the rest of the meeting is NSI for everyone.

**Worked example** (computed with `rating.choose`)

| needed facts on record | others' turns done / total | goal<sub>c</sub> | goal<sub>p</sub> | strategy |
|---|---|---|---|---|
| 25% | 4 / 6 | 2.5 | 3.75 | NSI |
| 50% | 5 / 7 | 5.0 | 7.0 | NSI |
| 67% | 5 / 7 | 6.7 | 9.3 | SSI |
| 100% | 5 / 6 | 10.0 | 10.0 | NSC |

With three or four needed facts per scenario the share is 0, 25, 33, 50, 67, 75 or 100%, so NSC
is chosen only once every needed fact is on the record.

**The three hidden steps of NSI**

| step | chair | others |
|---|---|---|
| 1 | what the decision needs, and what the record already supports | the same |
| 2 | what each other participant probably holds, and what would make them bring it up | for each own fact, whether its trigger has been met |
| 3 | a draft: whom to ask, and exactly what for | a draft, and which facts to reveal |

**Filtering**

6. After the meeting, the expert rates it 3 times, and the mean is taken. The bar is 8.0 if NSI
   was used, 8.5 if not. The rater sees only what was public.
7. Play all 4 attempts and keep **every** one that passes. If none passes, keep the best.
8. Turn each kept meeting into examples: one per spoken turn, with the plain prompt of that turn
   and the action as recorded. A corpus containing any strategy text is refused at load time.

```bash
python step1_generate.py --corpus dsi --expert_llm Qwen/Qwen3.5-9B --who all --rate_from round1 --signal exact --nsi_calls 1 --nsi_max_tokens 384 --goal_c 7.5 --goal_c_high 8.5 --goal_p 8.5 --filter rating --rating_samples 3 --rating_max_tokens 512 --accept_with_nsi 8.0 --accept_without_nsi 8.5 --max_attempts 4 --keep passing --corpus_actions spoken --expert_temperature 1.0 --expert_top_p 0.95 --expert_top_k 0 --advisor_max_tokens 160 --chair_max_tokens 96 --settle_max_tokens 768 --split train --seed 1 --workers 8
```

| `--corpus` | what is injected |
|---|---|
| `dsi` | the dynamic rule: **the method** |
| `raw` | nothing; same expert, loop and filter: the control |
| `nsi`, `ssi` | always that strategy |

No API is called. The expert needs transformers 5.6 or newer (section 2.9). Add `--dry_run` to print
the number of model calls and stop.

**Saves** `corpus.jsonl`, `conversations.json` (every attempt, with both scores, the strategy and
why, the hidden thinking, the ratings), `kept_meetings.json`, `results.json`, six plots.

**Check:** `filter_agreement.png` (the expert's rating against the verifier), and the warning when
more than 95% or fewer than 5% of attempts pass.

## 6.3 Step 2 — fine-tune the student

1. Load the corpus. Hold out a random 10% of examples.
2. Play 10 valid meetings with the untrained model (probe).
3. Train LoRA (r 16, α 32, dropout 0.05) on Qwen3-8B: learning rate 1e-4, batch 32, cosine, 3%
   warm-up, 3 epochs. Only the action's tokens are scored.
4. Measure held-out loss before training and after each epoch. Save every epoch.
5. `student/` is the epoch with the lowest held-out loss. Play the 10 meetings again.

```bash
python step2_train.py --corpus_run dsi --llm Qwen/Qwen3-8B --lora_r 16 --lora_alpha 32 --lora_dropout 0.05 --lr 1e-4 --epochs 3 --batch_size 32 --scheduler cosine --warmup_ratio 0.03 --cutoff_len 4096 --max_grad_norm 1.0 --weight_decay 0.0 --val_split random --val_size 0.1 --checkpoint best_loss --seed 1
```

**Saves** `student/`, `checkpoints/`, `train_log.json`, `eval_log.json`, `held_out_examples.json`,
`conversations.json`, `loss.png`, `lr.png`, `grad_norm.png`, `token_lengths.png`, `probes.png`.

## 6.4 Step 3 — validate every checkpoint

1. Play the 45 valid scenarios with the untrained model and with each epoch. Plain prompts only.
2. Compare by scenario. Step 3 reports whether another epoch beats the chosen one on valid; it does
   not change the choice.

```bash
python step3_validate.py --train_run dsi --checkpoints all --split valid --student_temperature 0 --temperature 0.8 --top_p 0.95 --top_k 20 --advisor_max_tokens 160 --chair_max_tokens 96 --settle_max_tokens 768 --sdiv auto --sdiv_alpha 10 --seed 1
```

## 6.5 Step 4 — the test set

```bash
python step4_evaluate.py --arm student --train_run dsi --split test --student_temperature 0 --temperature 0.8 --top_p 0.95 --top_k 20 --advisor_max_tokens 160 --chair_max_tokens 96 --settle_max_tokens 768 --sdiv auto --sdiv_alpha 10 --seed 1
```

| row | how |
|---|---|
| untrained | `--arm untrained` |
| Raw (control) | steps 1–4 with `raw` |
| **SOTOPIA-Ω** | steps 1–4 with `dsi` |
| always NSI, always SSI | steps 1–4 with `nsi`, `ssi` |
| teacher (reference) | `--arm teacher --corpus dsi` (Qwen3.5-9B on the test set) |

```bash
python compare.py --runs untrained student_raw student_dsi student_nsi student_ssi --baseline untrained
```

Use `--baseline student_raw` to see what the injection adds over filtered self-play.

## 6.6 Decisions

You chose the alternative column for O1–O14.

| | decision | used here | switch to the plan's first column |
|---|---|---|---|
| O1 | who is injected and trained | every participant | `--who chair` |
| O2 | the expert | Qwen3.5-9B, local | `--expert_llm Qwen/Qwen3-8B` |
| O3 | what chooses the strategy | exact scores | `--signal rating` (the paper's) |
| O4 | when injection starts | after round one | `--rate_from opening` |
| O5 | the slow workflow | one hidden call | `--nsi_calls 3` |
| O6 | the settlement | never injected | `--inject_settlement` |
| O7 | the filter | the expert's final rating | `--filter verifier` |
| O8 | meetings kept | every passing attempt | `--keep best` (the paper's) |
| O9 | corpus | spoken turns only | `--corpus_actions all` |
| O10 | training | r 16, α 32, dropout 0.05, lr 1e-4 | `--lora_r 8 --lora_alpha 16 --lora_dropout 0 --lr 5e-5` |
| O11 | held-out data, checkpoint | random 10%, lowest loss | `--val_split scenario --checkpoint final` |
| O12 | rows | untrained, Raw, Ω, teacher, always-NSI, always-SSI | fewer corpora |
| O13 | decoding | expert 1.0, student greedy | `--expert_temperature 0.8 --student_temperature -1` |
| O14 | extra metrics | information metrics, S_div | `--sdiv off` |
| O15 | seeds | 1 (the default, as you asked) | `--seed` |

## 6.7 Is this SOTOPIA-Ω?

The pipeline is the paper's, stage by stage: expert self-play, two scores, the threshold function
and its numbers, three strategies, no return from NSI, up to 4 attempts, the filter's two bars,
plain-prompt examples, LoRA fine-tuning, plain-prompt evaluation.

**Deviations to report:** an expert hardly larger than the student (9B and 8B; the paper has 72B and
7–8B); exact progress scores instead of the expert's ratings, with a projection
formula that is this project's; injection only after round one; the negotiation workflow rewritten
as three thinking steps, because CSA has no opposed goals; every passing attempt kept; spoken turns
only; verifier scores instead of a GPT-4 judge.

**Against the older implementation:** the paper's three strategies and scores instead of two
strategies and a stall rule; the authors' prompt files stored verbatim with listed edits; a Raw
control; everyone trained instead of the chair.

## 6.8 What to expect

- **Most of a meeting cannot be injected.** Only 973 of the 5,289 spoken train turns (18%) are
  eligible, and 302 of the 720 scenarios (42%) have none. There, a `dsi` meeting is played exactly
  like a `raw` one. Any gap between Ω and Raw has to come from fewer than one example in five.
- **The strategy is chosen from the answer key** during generation, so the teacher row is not a
  fair method row.
- **Raw against Ω is the clean contrast.** Untrained against Ω also contains plain distillation from
  Qwen3.5-9B.
- **Not comparable with chair-only baselines:** the student plays everyone, greedily. `--who chair`
  with `--student_temperature -1` gives the comparable setting; run the untrained row the same way.
- **The held-out loss is optimistic:** the random split puts turns of one meeting on both sides.
- **Cost:** 26,900–30,800 expert calls per corpus, roughly 30 million input tokens, on your own GPU.
  Try `--limit 20` first. The corpus has between about 5,000 and 19,900 examples.
- **Not tested:** Qwen3.5-9B itself, and `student.py` on a GPU or with Qwen3-8B. It
  has run on a small random model.
