# PPDPP on the new CSA dataset

[PPDPP](https://arxiv.org/abs/2311.00262) (Deng et al., ICLR 2024): a small RoBERTa
"planner" picks a dialogue act for the decision-maker (the chair) at each of its turns, a
frozen language model turns the act into words, and the planner is trained first on
act-labelled turns and then by REINFORCE against an LLM critic.

Written from scratch for the new dataset. Nothing is imported from the old `baselines/`
tree. `PLAN.md` is the plan this was built from. The section "What was found while
building this" below lists where the build departed from that plan, and why.

## Run it

All commands are run from the `new_baselines/` folder.

**0. Check the machine (one minute, no GPU, no downloads):**

```bash
python -m common.selftest
```

```bash
python ppdpp/smoke_test.py
```

The first checks the dataset and the shared environment (13 checks). The second runs all
four steps on a few scenarios with a scripted model. **Run the smoke test on the training
machine before a real run:** it exercises the PyTorch planner code on a small random model.
The real RoBERTa planner has not been run yet.

**1. Build the warm-start data** (720 train + 45 valid meetings, no planner, each chair
turn labelled with an act):

```bash
python ppdpp/step1_make_sft_data.py --llm Qwen/Qwen3-8B --temperature 0.8 --top_p 0.95 --top_k 20 --seed 1
```

**2. Warm-start the planner** (supervised):

```bash
python ppdpp/step2_sft.py --llm Qwen/Qwen3-8B --planner roberta-large --epochs 10 --lr 6e-6 --batch_size 8 --warmup_steps 400 --weight_decay 0.01 --max_grad_norm 1.0 --max_seq_length 512 --dropout 0.5 --probe_meetings 10 --seed 1
```

Step 2 also plays `--probe_meetings` valid meetings with the planner chairing greedily, once
before training and once with the kept checkpoint (the critic is not called), and saves
them to `conversations.json` with their scores under `probes` in `results.json` and in
`probes.png`: every step saves conversations. This loads the meeting model (`--llm`);
`--probe_meetings 0` skips it.

**3. Reinforcement learning** (REINFORCE against the critic):

```bash
python ppdpp/step3_rl.py --llm Qwen/Qwen3-8B --planner roberta-large --episodes 1000 --lr 1e-6 --gamma 0.999 --critic_samples 10 --critic_temperature 1.1 --return_norm running --eval_every 100 --select_by critic_reward --seed 1
```

**4. The full test set** (335 meetings = 135 seen + 200 unseen):

```bash
python ppdpp/step4_evaluate.py --llm Qwen/Qwen3-8B --planner roberta-large --policy rl --split test --seed 1
```

Every value shown is the default, so `python ppdpp/stepN_....py` alone does the same
thing. Each step finds the previous step's newest finished run by itself.

Useful variations:

| what | how |
|---|---|
| a quick trial on a few scenarios | add `--limit 20` to any step |
| the whole dataset (1100) instead of the test set | step 4 with `--split all` |
| the no-planner control (report this next to PPDPP) | step 4 with `--policy none` |
| the planner before RL | step 4 with `--policy sft` |
| random acts | step 4 with `--policy random` |
| a local model folder | `--llm /path/to/model`, `--planner /path/to/roberta-large` |
| resume a run that died | rerun the same command with the same `--run_name` |
| upstream PPDPP's return normalisation | step 3 with `--return_norm episode` |

## What every run saves

`ppdpp/runs/<step>/<run_name>/` (run name = a timestamp unless `--run_name` is given):

| file | what is in it |
|---|---|
| `config.json` | every hyperparameter, the command line, the dataset's name and sha256, the split's hash |
| `log.txt` | everything printed |
| `results.json` | the numbers for that step, and a `warnings` list when something looks wrong |
| `conversations.json` | every meeting, turn by turn (details below) |
| `*.png` | the plots listed below |

Each turn in `conversations.json` records who spoke, the text, the raw model output, the
facts put on the record, and the act the planner chose. Each meeting also records the
settlement, every check's pass/fail, each fact's kind (decisive / supporting /
distractor), every malformed model output, and the critic's verdicts and rewards.

Step-specific files:

| step | extra files |
|---|---|
| 1 | `sft_data.json` (the labelled turns), `label_distribution.png` |
| 2 | `planner/` (best checkpoint), `predictions.json`, `loss.png`, `valid_metrics.png`, `confusion_matrix.png` |
| 3 | `planner_best/`, `planner_last/`, `train_log.json` (one row per episode: acts, probabilities, rewards, returns, loss), `valid_conversations.json`, `loss.png`, `reward.png`, `pass_rate.png`, `acts.png` |
| 4 | `paper_table.txt` (the row for the table, also tab-separated), `by_domain.png`, `by_participants.png`, `acts.png` |

## How a meeting runs

Defined once in `common/meeting.py` and shared by every baseline.

- **Order and length.** Speakers follow the scenario's own `turn_order`, and the meeting
  is at most `turn_cap` utterances, the settlement included.
- **Shape.** The chair opens, every advisor speaks once, then (when the cap allows, 620
  of 1100 scenarios) the chair speaks again and 1–3 advisors answer. The chair then
  records the settlement.
- **Planner decisions.** The planner chooses an act at the chair's free turns: one per
  meeting in 480 scenarios, two in 620. Choosing `decide` settles early.
- **Reveals.** An advisor replies `{"say": ..., "reveal": [fact ids]}`. A revealed fact's
  exact text goes on a public record everyone sees. That record is what the provenance
  checks read. Each advisor sees its own facts with their trigger ("you bring this up
  when…") and motive.
- **Scoring.** `common/verifier.py` evaluates the dataset's own check expressions, with
  the same rules as the main method's environment.

## Is this PPDPP?

| component | PPDPP paper | here |
|---|---|---|
| planner | RoBERTa-large + linear head over the act set, dropout 0.5 | same |
| planner input | dialogue history, newest turns, 512 tokens | same |
| warm start | cross-entropy on annotated system turns, lr 6e-6, 10 epochs, warm-up 400 | same, with labels from an LLM annotator (no human-labelled meetings exist) |
| RL | REINFORCE, lr 1e-6, γ 0.999, one update per dialogue, 1000 dialogues | same |
| reward | LLM critic, 10 samples at T = 1.1, verdict → number, averaged | same |
| acted turn | frozen LLM renders the act | same |
| user side | one LLM-simulated user | 4–6 LLM-simulated advisors, in the dataset's order |
| test time | greedy act | same |
| per-dataset parts | act set, user persona, critic wording | `ask / followup / share / decide`; persona with personality, facts, triggers, motives; a critic that asks whether the decision reflects the facts that bear on it |

Three deviations remain, each forced and each switchable:

1. **Return normalisation** (`--return_norm running`). Upstream standardises returns
   inside each dialogue. With two planner steps that always gives −0.707 and +0.707 in a
   fixed order, whatever happened. So the default standardises against the last 500
   returns across meetings. `--return_norm episode` is upstream.
2. **Reward for a turn with no decision yet: −0.1.** This is PPDPP's own value for "no
   deal yet" in its bargaining task. Using −1 for it, as the old port did, would make
   settling blind on the first turn score better than asking and then settling well.
3. **Dropout is off for greedy test-time acts.** Upstream leaves it on, which makes
   "greedy" random.

## What was found while building this

**About the dataset**

- **Three or four facts have to be revealed** (3 in 732 scenarios, 4 in 368), each held by
  a different participant. In the previous version it was 5.7 on average.
- **One reveal per turn is enough.** That is the main environment's rule and the default
  here, and every scenario can be solved under it. `--max_reveals_per_turn 0` lifts it.
- **The chair gets very few turns:** two in 620 scenarios and one in 480.
- **The checks accept paraphrase.** Most accept several wordings, or "at least 2 of these
  3", and `"6 trucks"` passes where `"6"` is asked for. Only 9 checks (in 8 scenarios)
  still compare a whole field with fixed strings, most of them as one option among
  several. The list is in `data/audit_report.json`.
- **Putting a distractor on the record or citing it fails nothing.** The check that
  punished it is gone from the dataset. Distractors are still counted.
- **Some facts say the answer.** In 292 scenarios (109 of the 335 test scenarios) a private
  fact ends with an acceptance condition word for word ("So the desk must receive a
  commitment to ...").
- **All 1100 scenarios are solvable.** A perfectly played meeting passes every check
  under this protocol, so 100% is reachable.
- **One harmless oddity.** In `friends_family_informal_72`, a decisive fact's `why` note
  repeats the fact's own text word for word.

**About PPDPP on this task**

- **The planner has little to plan.** With one or two decisions per meeting, expect PPDPP
  to land close to the no-planner control. Run `--policy none` and `--policy sft`
  alongside it. If RL does not beat the warm start on valid, step 3 says so and step 4
  evaluates the warm start.
- **The warm-start corpus is thin on `decide`.** A chair given no act never settles
  before it has to, so `decide` labels come only from forced settlement turns. Step 1
  warns if any act has fewer than 20 training examples, and step 2 warns if the planner
  only learned label frequencies.
- **Two bugs in upstream PPDPP are not reproduced.** Upstream leaves dropout on at test
  time, and it feeds the planner an empty input when the newest turn alone exceeds the
  input window.

**Departures from `PLAN.md`**

- **Explicit reveals replace the text-matching disclosure detector.** The main method's
  environment uses explicit reveals, and a matcher would add measurement error to every
  provenance check.
- **The split is seen/unseen, not 70/10/20.** It mirrors the main method's structure: two
  held-out domains, plus 15 test scenarios from each of the other nine. A flat split
  would not give the seen and unseen columns of the paper table.
- **The reward for "no decision yet" changed** (deviation 2 above).

**Settings to confirm.** These must match the main method on the new data, or be changed
here:

- **The split:** `data/split.json`. Replace it with the main method's own split if that
  differs.
- **The dialogue model:** `--llm`, default `Qwen/Qwen3-8B` with thinking off.
- **The turn protocol:** the dataset's order with the settlement inside the cap.
  `--settle_outside_cap` gives the chair one more turn.
- **Reveals per turn:** `--max_reveals_per_turn`, default 1.
