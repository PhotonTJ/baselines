# 9. Side by side

## 9.1 Which rows may be compared

A row is comparable with another only if the same participants were changed, decoded the same way.
With the defaults, the six baselines fall into three groups.

| baseline | who is changed | the changed model at test | comparable setting |
|---|---|---|---|
| PPDPP | chair | sampled, 0.8 | as is |
| EPO | chair | sampled, 0.8 | as is |
| DAT | chair | sampled, 0.8 | as is |
| Sotopia-ToM | **everyone** | sampled, 0.8 | `--who chair` |
| SOTOPIA-Ω | **everyone** | **greedy** | `--who chair` from step 1, `--student_temperature -1` |
| Sotopia-RL | **everyone** | **greedy** | `--who chair --student_temperature -1` |

> **Before the paper table is filled in, choose one setting for the main column.** The chair-only,
> sampled setting is available for all six. The current defaults of Sotopia-ToM, SOTOPIA-Ω
> and Sotopia-RL are the ones you chose; they fit a second table with their own controls.

**Every baseline has its own control.** Compare each method with the control that was run under the
same settings.

| baseline | control row | row between control and method |
|---|---|---|
| PPDPP | `--policy none` | `--policy sft` |
| EPO | `--policy none` | `--policy base` |
| Sotopia-ToM | `--arm none` | `basic`, `cot` |
| SOTOPIA-Ω | `--arm untrained` | the `raw` student |
| Sotopia-RL | `--arm untrained` | `--arm bc`, Goal-RL |
| DAT | `--arm unsteered` | `--arm selfclone` |

## 9.2 What is trained, and on what signal

| baseline | trained model | size | learning signal | answer key used in training |
|---|---|---|---|---|
| PPDPP | RoBERTa-large planner | about 355M | LLM critic's verdict | the critic sees the needed and decisive facts |
| EPO | strategist | LoRA r 16 | pass rate, credited by an LLM judge | the score only |
| Sotopia-ToM | – | – | – | none |
| SOTOPIA-Ω | student | LoRA r 16 | imitation of a Qwen3.5-9B expert | needed facts choose the strategy |
| Sotopia-RL | policy, reward model | LoRA r 8 each | attributed goal, knowledge, relationship | checks, decisive and needed facts |
| DAT | planner and RL head | two MLPs, 4096 wide | pass rate | the score only |

The key is only ever used on **train** scenarios. It is never in a prompt of a participant.

## 9.3 Hyperparameters

| | PPDPP | EPO | SOTOPIA-Ω | Sotopia-RL | DAT |
|---|---|---|---|---|---|
| first stage | cross-entropy | – | fine-tuning | cloning | self-cloning |
| learning rate | 6e-6 | – | 1e-4 | 1e-4 | 1e-3 |
| epochs, batch | 10, 8 | – | 3, 32 | 3, 2 | 10, 16 |
| second stage | REINFORCE | weighted likelihood | – | reward model, GRPO | TD3+BC |
| learning rate | 1e-6 | 1e-5 or 1e-4 | – | 4e-5; 5e-6 | critic 1e-5, actor 1e-6 |
| length | 1000 episodes | 3 epochs | – | 8000 steps; 2 epochs | 750 steps |
| discount | 0.999 | 0.99 | – | – | 0.99 |
| checkpoint chosen by | critic reward on valid | pass rate on valid | held-out loss | BC: held-out loss; GRPO: the last | pass rate on valid |

## 9.4 Cost in meetings

For the main row of each baseline, with the defaults.

| baseline | train | valid and probes | test | besides meetings |
|---|---|---|---|---|
| PPDPP | 720 + 1,000 | 45 + 20 + 495 | 335 | 10 critic samples per judged outcome |
| EPO | 2,880 | 135 | 335 | 2,880 judge calls |
| Sotopia-ToM | 0 | 225 (five arms) | 335 per arm | up to 2.6 × the calls per meeting |
| SOTOPIA-Ω | 2,880 with Qwen3.5-9B | 20 + 180 | 335 | ratings and hidden thinking, also by the expert |
| Sotopia-RL | 720 | 40 + 180 | 335 | about 169,000 GRPO candidates |
| DAT | 720 + 2,880 | 40 + 315 | 335 | about 16,700 backward passes through the 8B |

A plain meeting is 6 to 12 model calls, 8.3 on average. The test set is 2,758 calls for a plain meeting. Every extra row
of the table adds 335 test meetings.

## 9.5 Expectations common to all six

- **Small gaps are likely.** The chair has one or two free turns. Measure the noise floor first: the
  control against itself with another seed.
- **One seed.** Paired comparisons show differences beyond scenario-to-scenario noise. They do not
  show seed-to-seed noise.
- **45 valid meetings choose checkpoints.** A few points between two of them is chance.

# 10. Running it

## 10.1 Order of work on the GPU machine

1. **Install** `requirements-vllm.txt` in a new environment and download the models: `python download_models.py`.
2. **Run every self-test and smoke test,** and check vLLM on the GPU.

```bash
python -m common.selftest
python ppdpp/smoke_test.py
python test_vllm.py
python test_vllm.py --model Qwen/Qwen3-8B
```

Then, inside `epo/`, `sotopia_tom/`, `sotopia_omega/`, `sotopia_rl/` and `dat/`:

```bash
python selftest.py
python smoke_test.py
```

3. **Read the smoke test's last line.** It must say the test passed **and** that the training code
   was exercised. A scripted student means PyTorch was not used.
4. **Try every step:** `python run_all.py --name trial --limit 20`, and read the warnings.
5. **Measure the control and its noise** (seeds 1 and 2).
6. **Run the baselines:** `python run_all.py` (section 2.9).

## 10.2 Run names

Each step finds the newest finished run of the step before it. DAT, Sotopia-RL and SOTOPIA-Ω use
explicit names in their default commands. To use a particular run:

| baseline | flags |
|---|---|
| PPDPP | `--sft_data`, `--sft_run` |
| EPO | `--collect_run`, `--train_run` |
| SOTOPIA-Ω | `--corpus_run`, `--train_run` |
| Sotopia-RL | `--collect_run`, `--train_run`, `--bc_from` |
| DAT | `--clone_run`, `--rl_run`, `--buffer_run` |

## 10.3 What has been tested

Self-tests were rerun for this document on {{date}}, on a Windows laptop without a GPU.

{{status}}

## 10.4 Not tested anywhere

- Qwen3-8B, in any baseline.
- Any training or generation on a GPU. All PyTorch code has run on small random models on a CPU.
- vLLM itself. The code around it was tested with a stand-in that has vLLM's interface; its speed is
  not measured yet.
- Qwen3.5-9B, SOTOPIA-Ω's expert.
- Prompt lengths against the model's context, and GPU memory.

## 10.5 Still to be confirmed

| item | why it matters |
|---|---|
| the split, the turn protocol, reveals per turn, Qwen3-8B | must equal the main method's on this dataset |
| the setting of the main comparison (9.1) | decides which rows go in the paper table |
| Sotopia-ToM decisions S1, S3, S5, S6, S8, S9, S10, S12 | taken as the plan's defaults |
