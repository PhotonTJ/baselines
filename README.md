# new_baselines

Baselines re-implemented from scratch on the new CSA dataset, one folder per baseline.

| baseline | folder | built on | status |
|---|---|---|---|
| PPDPP | [`ppdpp/`](ppdpp/README.md) | the shared `common/` package | implemented; self-test and smoke test pass, the PyTorch code included, on a small random model |
| EPO | [`epo/`](epo/README.md) | nothing outside its own folder (its own copy of the data, split, meeting rules and verifier) | implemented; self-test and smoke test pass, the PyTorch code included, on a small random model |
| Sotopia-ToM | [`sotopia_tom/`](sotopia_tom/README.md) | nothing outside its own folder | implemented (prompting only, nothing trained); every participant prompted by default, `--who chair` for the comparable row; scripted self-test and smoke test pass; not yet run with a real model |
| SOTOPIA-Ω | [`sotopia_omega/`](sotopia_omega/README.md) | nothing outside its own folder | implemented with the plan's alternative column for O1–O14 and one seed: a local `Qwen/Qwen3.5-9B` expert generates the corpus, every participant is trained and played; scripted self-test (30 checks) and smoke test pass, the PyTorch code included, on a small random model; no real model run |
| Sotopia-RL | [`sotopia_rl/`](sotopia_rl/README.md) | nothing outside its own folder | implemented with the alternative column for R1, R2, R3, R6, R7, R8, R9, R14 and the default for the rest: Qwen3-8B self-play episodes, computed attribution, Goal/Knowledge/Relationship rewards, BC → reward model → GRPO on three adapters of one base, every participant trained and played (greedy); self-test (17 checks) and smoke test pass, the PyTorch code included, on a small random model |
| DAT | [`dat/`](dat/README.md) | nothing outside its own folder | implemented with the alternative column for D6, D7, D9 and the default for the rest: frozen Qwen3-8B, a planner that puts two embeddings in front of the chair's prompt, self-cloned through a PCA up-mapping, 2,880 exploration meetings, offline TD3+BC, checkpoint chosen on valid; self-test (23 checks) and smoke test pass, the PyTorch code included, on a small random model; no Qwen3-8B run yet |

`epo/` is self-contained and is run from inside its own folder; its commands are in
[`epo/README.md`](epo/README.md). `python epo/selftest.py` (run from `epo/`) checks that
its copy of the environment gives the same split, prompts and scores as `common/` on all
1100 scenarios. The rest of this file describes `common/` and PPDPP.

Dataset: `data_new.zip` (December 2026). 11 domains × 100 scenarios = 1100 meetings with 5–7
participants, in three files: train, val, test. It replaced an earlier version of the same
meetings; results on the two are not comparable, and no step reads a run made on the other.

## Setup

Run everything from this folder. On a new machine (Vast.ai), `docs/run_commands.md` has every
command from upload to results. More on the models: [Local models and vLLM](#local-models-and-vllm).

```bash
pip install -r requirements-vllm.txt # GPU machine, in a new environment (Linux)
                                     # without vLLM: pip install -r requirements.txt
python download_models.py            # about 37 GB
```

The 3 dataset files are already in `data/raw/`, here and in every self-contained folder.

Check the data and the shared environment (about a minute, no GPU, no model):

```bash
python -m common.selftest
```

It must print `15 of 15 checks passed`.

## Running a baseline

Every baseline follows the same shape: three step commands, then a fourth that runs the
full test set. For PPDPP:

Check the scripts on the training machine first (about a minute, scripted model):

```bash
python ppdpp/smoke_test.py
```

Step 1, build the warm-start data:

```bash
python ppdpp/step1_make_sft_data.py --llm Qwen/Qwen3-8B --temperature 0.8 --top_p 0.95 --top_k 20 --seed 1
```

Step 2, supervised warm start of the planner:

```bash
python ppdpp/step2_sft.py --planner roberta-large --epochs 10 --lr 6e-6 --batch_size 8 --warmup_steps 400 --weight_decay 0.01 --seed 1
```

Step 3, reinforcement learning:

```bash
python ppdpp/step3_rl.py --llm Qwen/Qwen3-8B --planner roberta-large --episodes 1000 --lr 1e-6 --gamma 0.999 --critic_samples 10 --critic_temperature 1.1 --return_norm running --eval_every 100 --seed 1
```

Step 4, the full test set (335 meetings = 135 seen + 200 unseen):

```bash
python ppdpp/step4_evaluate.py --llm Qwen/Qwen3-8B --planner roberta-large --policy rl --split test --seed 1
```

Every value shown is the default. Each step picks up the newest finished run of the step
before it.

Options that work on every step:

| option | effect |
|---|---|
| `--limit 20` | use only the first 20 scenarios of each split (a quick trial) |
| `--run_name NAME` | name the run folder; reusing the name of an unfinished run resumes it |
| `--llm /path/to/model` | a model folder that is not in `MODELS_DIR` |
| `--help` | every setting that step uses, with its default |

Options and comparison rows specific to PPDPP are in [`ppdpp/README.md`](ppdpp/README.md).

## Local models and vLLM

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

## What a run saves

Each run of each step writes its own folder, `<baseline>/runs/<step>/<run_name>/`:

| file | contents |
|---|---|
| `config.json` | every hyperparameter, the command line, the dataset's name and sha256, the split's hash |
| `log.txt` | everything printed |
| `results.json` | the numbers for that step, with a `warnings` list when something looks wrong |
| `conversations.json` | every meeting, turn by turn: speaker, text, raw model output, facts revealed, settlement, each check's pass/fail |
| `*.png` | plots (loss, reward, pass rate, act usage, confusion matrix, per-domain bars) |
| `paper_table.txt` | step 4 only: the row for the paper table |

Model checkpoints (`*.pt`) are written next to these and are ignored by git.

## The reported numbers

Computed by `common/metrics.py` with the same definitions as the paper table:

| column | definition |
|---|---|
| Pass Rate | mean over meetings of checks passed / checks total |
| Solved | share of meetings where every check passed |
| Content | content checks passed / total, pooled over meetings |
| Prov. | provenance checks passed / total, pooled over meetings |
| Turns | mean utterances up to the settlement, over meetings that settled |

Scores come from the dataset's own check expressions, evaluated by `common/verifier.py`
with the same rules as the main method's environment.

## The split

The dataset's own train, val and test files, listed in `data/split.json`:

| split | scenarios | what |
|---|---|---|
| `train` | 720 | 80 from each of 9 domains |
| `valid` | 45 | 5 from each of the same 9 domains |
| `test_seen` | 135 | 15 from each of the same 9 domains |
| `test_unseen` | 200 | all of `friends_family_informal` and `informal_commerce_bargaining` |

To move to another version of the dataset, replace the three files in every `data/raw/`, run
`python -m common.data --rebuild` here and `python data.py --rebuild` in each
self-contained folder, and update `SPLIT_SHA256` in the six `data.py` files. The
self-tests then say which numbers changed.

## How a meeting runs

Defined once in `common/meeting.py` and used by every baseline:

- **Order and length.** Speakers follow the scenario's own `turn_order`. The meeting is at
  most `turn_cap` utterances, the settlement included.
- **Shape.** The decision-maker (the chair) opens, and every other participant speaks
  once. When the cap allows (620 of 1100 scenarios), the chair speaks again and 1–3
  participants answer. The chair then records the settlement.
- **Reveals.** A participant replies `{"say": ..., "reveal": [fact ids]}`. A revealed
  fact's exact text goes on a public record that everyone sees, and the provenance checks
  read that record. A turn may reveal one fact.
- **What a baseline controls.** Only what the chair does on its free turns. Everything
  else is fixed here.

## Layout

```
common/
  data.py        the dataset, its sha256 manifest, the split
  meeting.py     the meeting: turn protocol, advisors, reveals, the record of a meeting
  prompts.py     what each participant is shown
  verifier.py    scoring against the dataset's own checks
  metrics.py     the table columns
  llm.py         the language model: local Hugging Face, OpenAI-compatible server, or mock
  localmodel.py  finds model folders, batches generation, plays meetings in parallel
                 (the same file is in every baseline folder)
  runlog.py      run folders, JSON output, resumable conversation logs, plots
  oracle.py      builds a passing answer per scenario (tests only; never shown to a model)
  mock_llm.py    scripted model for smoke tests
  selftest.py    15 checks on the data and the environment
data/
  raw/                 the 3 dataset files
  manifest.json        their sha256
  split.json           the split
  audit_report.json    measurements written by the selftest
ppdpp/           the PPDPP baseline
epo/             the EPO baseline, self-contained (own data/, own requirements.txt)
sotopia_tom/     the Sotopia-ToM baseline, self-contained (prompting only, nothing trained)
sotopia_omega/   the SOTOPIA-Ω baseline, self-contained (expert self-play corpus, LoRA student)
sotopia_rl/      the Sotopia-RL baseline, self-contained (attributed rewards, reward model, GRPO)
download_models.py  puts the models in MODELS_DIR
run_all.py       runs all steps on every GPU
test_parallel.py checks of localmodel.py and run_all.py, and a speed test
dat/             the DAT baseline, self-contained (frozen model, planner, offline RL)
requirements.txt
```

## Adding a baseline

1. Create a folder next to `ppdpp/`.
2. Drive the chair through `common.meeting.Meeting`:
   - `advance()` runs the other participants until the chair is up. It returns `"chair"`
     (a free turn), `"closing"` (the chair must settle now) or `"done"`.
   - On a free turn, call `chair_speak(instruction)` or `chair_settle()`.
   - `record()` returns the finished meeting with its scores.
3. Use `common.runlog.Run` and `common.runlog.Conversations` so the run folder has the
   same files as every other baseline.
4. Do not edit anything under `common/` for one baseline. Two baselines scored by
   different rules are not comparable.
5. A baseline that must be self-contained (as `epo/` is) carries its own copy of the
   environment instead. It then needs a check like the last one in `epo/selftest.py`,
   which compares the copy with `common/` on every scenario, and any change to the meeting
   rules has to be made in both places.

## Things to know before reading a results table

- **The chair has one or two free turns per meeting** (one in 480 scenarios, two in 620).
  Methods that plan the chair's turns have little room to differ.
- **One reveal per turn**, as in the main environment, and the participants are told so.
  `--max_reveals_per_turn 0` lifts the limit. All 1100 scenarios are solvable either way.
- **Three or four facts have to be revealed**, each by a different participant. Revealing or
  citing a distractor fails nothing.
- **In 292 scenarios a private fact states an acceptance condition word for word** (109 of
  the 335 test scenarios).
- **All 1100 scenarios are solvable** under this protocol: a perfectly played meeting
  passes every check.

## Settings to confirm

These are defaults chosen during the build. They must match what the main method uses on
the new dataset, or be changed here:

| setting | default | where |
|---|---|---|
| split | seen/unseen as above | `data/split.json` |
| dialogue model | `Qwen/Qwen3-8B`, thinking off | `--llm` |
| turn protocol | dataset order, settlement inside `turn_cap` | `--settle_outside_cap` gives the chair one more turn |
| reveals per turn | 1 | `--max_reveals_per_turn` |
