# 2. The shared environment

Everything in this chapter is the same for all six baselines. PPDPP imports it from
`common/`. The other five carry their own copy, and each self-test compares that copy with
`common/` on all 1100 scenarios: split, scores, prompts, and a scripted meeting turn for turn.

## 2.1 The dataset

Source: `data_new.zip` (December 2026), copied byte for byte: `train.json`, `val.json` and
`test.json`, 1100 scenarios from 11 domains. `data/manifest.json` holds the sha256 of each file,
and the loader refuses a file that does not match. Every run records the dataset's sha256. A run
made on another version is never resumed, and no later step reads it.

| per scenario | value |
|---|---|
| participants | 5 (364 scenarios), 6 (368), 7 (368) |
| turn cap | 7 to 12 utterances, the settlement included |
| private facts | 12.8 on average: 5.1 decisive, 2.4 supporting, 5.3 distractors |
| facts that must be revealed | 3 (732 scenarios) or 4 (368), each held by a different participant, never by the chair |
| content checks | 7.1 on average (7,835 in all) |
| provenance checks | 5.1 on average (5,628 in all) |

**What a scenario holds**

| field | content | who sees it |
|---|---|---|
| `description`, `shared_context` | the situation | everyone |
| `agents` | name, role, personality | name and role: everyone. Personality: its owner |
| `private_facts` | text, owner, **trigger** (what brings it up), **motive** (why its owner would rather not) | the owner. The trigger and motive are shown to non-chair owners only |
| `c_f`, `c_f_reason` of a fact | 1–5: how far saying it would expose its owner's motive | nobody; not used |
| `interaction_config` | `turn_order`, `turn_cap` | the environment |
| `settlement_schema` | the fields of the decision | the chair, when settling |
| `content_checks`, `provenance_checks`, `decisive_facts`, `decoy_facts`, `acceptance_conditions` | the answer key | **no participant, ever** |

**Compared with the previous version** (eleven files, commit `448233552979`, the same 1100
meetings): 3 or 4 facts have to be revealed instead of 5.7 on average; the check that failed a
settlement for crediting a distractor is gone; content checks accept paraphrase; many fact texts
and acceptance conditions were edited; the split changed. **Scores on the two versions are not
comparable.**

**Worth knowing.** In 292 scenarios (109 of the 335 test scenarios) a private fact ends with an
acceptance condition word for word ("So the desk must receive a commitment to ..."). Every
scenario needs one of the chair's own facts cited in `justification_fact_ids`.

## 2.2 The split

The dataset's own: `train.json`, `val.json`, and `test.json` by its `eval_group` field. Listed in
`data/split.json`.

| split | scenarios | composition |
|---|---|---|
| train | 720 | 80 from each of 9 domains |
| valid | 45 | 5 from each of the same 9 domains |
| test, seen | 135 | 15 from each of the same 9 domains |
| test, unseen | 200 | all of `friends_family_informal` and `informal_commerce_bargaining` |

## 2.3 One meeting, step by step

```flow
chair: Chair opens :: turn 1
other: Every other participant :: speaks once, may reveal facts
chair: Chair again :: only if the cap allows: 620 of 1100
other: 1 to 3 participants :: answer, may reveal facts
eval: Chair settles :: JSON decision, scored by the verifier
```

1. **Order.** Speakers follow the scenario's `turn_order`, cycling. The chair is always first.
2. **A chair turn is free or closing.** If no other participant could speak again before the
   cap, the chair must settle (`closing`). Otherwise the baseline decides what the chair does.
   This gives one free chair turn in 480 scenarios and two in 620.
3. **What a participant is shown.** The description, the roster, the shared context, its own
   private facts, the record, and the meeting so far. Nothing else.
4. **A non-chair turn** returns JSON: `{"say": "...", "reveal": ["PF3"]}`. The instruction is to
   reveal a fact only when what was said matches its trigger.
5. **Reveal rule.** A reveal is accepted only if the fact exists, belongs to the speaker and is
   not already on the record. Its exact text is then added to the record. A turn may reveal
   one fact; if a reply names more, the first counts. Everything rejected is logged under `problems`.
6. **Broken JSON is recovered, never guessed.** A reply cut off mid-object still yields its
   `say` text and its fact ids; a reply with no JSON is used as plain speech with no reveal.
   Both are counted.
7. **Settlement.** The chair returns JSON with `decisions`, `credited_facts`, `commitments` and
   `justification_fact_ids`. If the closing settlement cannot be read, the meeting ends
   unsettled and every check fails.

The loop every baseline drives (`meeting.py`):

```python
m = Meeting(scenario, llm, cfg)
while True:
    state = m.advance()               # runs the other participants' turns
    if state == "done":    break
    if state == "closing": m.chair_settle(instruction); break
    m.chair_speak(instruction)        # the one slot a chair-only baseline fills
record = m.record()                   # transcript, record, settlement, every check
```

> **One reveal per turn** is the main method's rule. The prompt states it. `--max_reveals_per_turn 0`
> lifts it. Every scenario is solvable either way, because no participant holds more than one fact
> that has to be revealed.

## 2.4 Scoring

`verifier.py` evaluates the dataset's own check expressions. Each is parsed, every syntax node
is tested against a whitelist, and it is then evaluated with no builtins beyond `any`, `all`,
`len` and `sum`.

- **Content checks** read the settlement only.
- **Provenance checks** also read `revealed`, which is the environment's record. What the
  settlement claims was revealed is ignored.
- A check that raises an error fails. No settlement means every check fails.

| column in the paper table | definition |
|---|---|
| Pass Rate | mean over meetings of checks passed ÷ checks total |
| Solved | share of meetings where every check passed |
| Content | content checks passed ÷ total, pooled over meetings |
| Prov. | provenance checks passed ÷ total, pooled over meetings |
| Turns | mean utterances up to the settlement, over meetings that settled |

Every run also reports the share of meetings settled, the share of needed facts that reached
the record, distractors revealed, and malformed outputs. Sotopia-ToM, SOTOPIA-Ω, Sotopia-RL and
DAT add judge-free information metrics (IA, EFF, InfoMgmt, precision), read off the record.

## 2.5 Settings every baseline shares

| setting | value |
|---|---|
| dialogue model | `Qwen/Qwen3-8B`, bfloat16, thinking off |
| sampling | temperature 0.8, top-p 0.95, top-k 20 |
| tokens per turn | 160 (other participants), 96 (chair), 768 (settlement) |
| seed | 1. Each meeting is seeded from the run seed and its own key |
| comparison | paired by scenario |

Some baselines decode the chair or the trained model greedily at test time (SOTOPIA-Ω,
Sotopia-RL). Chapter 9 lists who does what.

## 2.6 What every run saves

`<baseline>/runs/<step>/<run_name>/`

| file | content |
|---|---|
| `config.json` | every hyperparameter, the command line, the dataset's name and sha256, the split's hash |
| `log.txt` | everything printed |
| `results.json` | the step's numbers and a `warnings` list |
| `conversations.json` | every meeting turn by turn: speaker, text, raw model output, reveals, what the method did at that turn, the settlement, every check's result, every malformed output. |
| `*.png` | the plots of that step |
| `paper_table.txt` | step 4: the row for the paper table |

**Resuming.** Meetings are appended to a partial file as they finish. Rerunning the same
command with the same `--run_name` keeps them. A finished run refuses to be overwritten, and a
resumed run refuses changed settings.

## 2.7 Facts about the dataset that shape every result

- **All 1100 scenarios are solvable** under this protocol: a perfectly played meeting passes
  every check.
- **`turn_cap` equals the number of needed facts plus 3** in every scenario.
- **The chair has one or two free turns.** Methods that plan the chair's turns have little room
  to differ from the control.
- **No needed fact is the chair's own.** The chair owns decisive facts (1,960 over the dataset),
  but it never has to reveal one. For the chair, the task is asking and settling, not sharing.
- **341 content checks in 266 scenarios contain an exact-match test:** `"6"` passes where
  `"6 trucks"` fails. This holds Solved down for every method.

## 2.8 Setup

PPDPP runs from `new_baselines/`. Every other baseline runs from inside its own folder. The
`requirements.txt` in `new_baselines/` covers all of them; each folder also has its own.

```bash
pip install -r requirements.txt    # for all baselines
python download_models.py          # about 37 GB (2.9)
python -m common.selftest          # must print: 15 of 15 checks passed
```

Each command in this document is one line; the page wraps it. The same commands are in each
baseline's `README.md`, where they are easier to copy.

Options that work on almost every step:

| option | effect |
|---|---|
| `--limit 20` | only the first 20 scenarios |
| `--run_name NAME` | name the run folder; reuse the name to resume |
| `--llm /path/to/model` | a model folder that is not in `MODELS_DIR` (2.9) |
| `--help` | every setting of that step with its source |

No step calls an API; every model is local.

## 2.9 Local models and vLLM

**Download the models once.** The steps read them from disk and never download:

```bash
python download_models.py          # about 37 GB; --list shows what is here
```

They go to `/workspace/models`, the large disk of a Vast.ai instance. For another folder set
`MODELS_DIR` before the download **and** before every run:

```bash
export MODELS_DIR=/path/to/models
```

| model | size | used by |
|---|---|---|
| `Qwen/Qwen3-8B` | 16.4 GB | every baseline |
| `Qwen/Qwen3.5-9B` | 19.4 GB | SOTOPIA-Ω, the expert of step 1 |
| `roberta-large` | 1.4 GB | PPDPP, the planner |
| `all-MiniLM-L6-v2` | 0.1 GB | SOTOPIA-Ω, the S_div column |

Each is fixed to one revision. A broken download goes on when the command is repeated. A step
whose model is missing stops with a message.

**The Qwen3.5 expert** of SOTOPIA-Ω's step 1 runs through vLLM like the rest. Without vLLM it needs
transformers 5.6 or newer (`requirements.txt`): 5.4 and 5.5 load it with random weights through
transformers, and the code stops. No step calls an API.

**vLLM writes the replies.** `requirements-vllm.txt` installs it; a step uses it by itself when it is
there and the GPU has room. The first lines of a run and `generated_by` in `results.json` say which
engine it was. Same prompts, sampling settings, token limits and stop tokens as before.

| steps | who generates |
|---|---|
| PPDPP 1–4; EPO 1, 2, 4; Sotopia-ToM 1–4; SOTOPIA-Ω 1, 3, 4; Sotopia-RL 1, 3, 4 | vLLM, trained adapters included |
| DAT 1–4 | vLLM for the replies; transformers beside it, for the planner's state and the self-clone. Needs about 50 GB free, so an 80 GB card; with less, transformers does both |
| EPO 3, SOTOPIA-Ω 2, Sotopia-RL 2 | transformers: these train the model |

| setting | default | effect |
|---|---|---|
| `--workers N` | 128 with vLLM (DAT 64), 32 with transformers, else 1 | meetings (or judge calls) at once. Sotopia-ToM through transformers: always 1 |
| `LLM_ENGINE` (environment) | – | `transformers` turns vLLM off; `vllm` stops the run if vLLM cannot be used |
| `VLLM_RESERVE_GB` (environment) | 3–14, by step | GPU memory vLLM leaves free |
| `VLLM_MAX_LEN` (environment) | 16384 | longest prompt + reply, in tokens |
| `GEN_BATCH` (environment) | 32 | transformers only: most sequences in one batch. If memory runs out it is halved |
| `--llm_device_map` | `one` | transformers only: the whole model on one GPU |

Each reply draws from random numbers of its own, tied to the seed, the meeting and the turn, so
`--workers` does not change which numbers a meeting uses; rounding can still change single words. The
two engines draw differently: the same seed gives other samples of the same distribution. **Run all
rows of one table with the same engine.**

PPDPP's step 3 updates the planner after every meeting, so its training meetings run one at a time.
Training passes take one sequence at a time.

**One GPU or several.** `run_all.py` runs one job per GPU and starts the next when a GPU is free. With one
GPU that means one job after another, the fast way with vLLM: it gives each job the whole card.

```bash
python run_all.py --list                        # every job, and what is finished
python run_all.py --name trial --limit 20       # a short trial of everything
python run_all.py                               # everything
python run_all.py --only ppdpp epo              # some baselines, with what they need
```

Output goes to `run_logs/<name>/<job>.log`, results to the usual run folders. The same command
started again goes on where it stopped. `--raw` adds SOTOPIA-Ω's Raw
control. One baseline by itself is a chain of steps and can use the second GPU only for
its comparison rows; both stay busy when several baselines run.

Check it, and measure the speed on the GPU machine:

```bash
python test_parallel.py --model Qwen/Qwen3-8B
```
