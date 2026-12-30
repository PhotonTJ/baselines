# DAT on the new CSA dataset

DAT (Li, Wang, Viégas, Wattenberg, *Dialogue Action Tokens: Steering Language Models in
Goal-Directed Dialogue with a Multi-Turn Planner*, arXiv 2406.11978; code
`likenneth/dialogue_action_token`), rebuilt from scratch for the 1100-scenario CSA dataset.
This folder needs nothing outside itself.

The method in four lines: the language model is never trained. Before each turn of the
chair, a small planner reads the model's hidden state at the end of the prompt and emits an
action in R^64; a fixed matrix turns it into two embeddings put in front of the prompt.
Stage 1 fits the planner so that this changes nothing (self-cloning). Stage 2 plays meetings
with noise around that action and trains the planner on them with offline RL (TD3+BC).

```
python selftest.py      # 23 checks, about a minute, no GPU
python smoke_test.py    # every step end to end on a few scenarios (run it on the GPU machine)
```

Models are read from `MODELS_DIR` (default `/workspace/models`), where `python
download_models.py` in the folder above puts them. 32
meetings are played at once and their replies generated in batches (`--workers`, and the
environment variable `GEN_BATCH`); with vLLM 64, see the README of the folder above.

## The four commands

Run from inside `dat/`. Every value shown is the default.

**1. Self-clone** (720 unsteered train meetings, then the fit)

```bash
python step1_selfclone.py --run_name selfclone --llm Qwen/Qwen3-8B --corpus_episodes 1 --upmap pca --action_dim 64 --n_prefix 2 --planner_hidden 4096 --clone_lr 1e-3 --clone_epochs 10 --clone_batch 16 --val_size 0.1 --temperature 0.8 --top_p 0.95 --top_k 20 --advisor_max_tokens 160 --chair_max_tokens 96 --settle_max_tokens 768 --probe_meetings 10 --seed 1
```

**2. Explore, then offline RL** (2,880 train meetings, then TD3+BC)

```bash
python step2_rl.py --run_name dat --clone_run selfclone --buffer_episodes 2880 --explore_sigma 0.25 --collect_temperature 0 --reward pass_rate --alpha 2.5 --gamma 0.99 --tau 0.005 --policy_noise 0.2 --noise_clip 0.5 --policy_freq 2 --batch_size 1024 --critic_lr 1e-5 --actor_lr 1e-6 --rl_steps 750 --max_delta 1.0 --save_every 150 --critic_check 0.1 --probe_meetings 10 --seed 1
```

**3. Every RL checkpoint on the valid split** (45 scenarios; the best one is chosen)

```bash
python step3_validate.py --rl_run dat --split valid --chair_temperature -1 --temperature 0.8 --top_p 0.95 --top_k 20 --seed 1
```

**4. The full test set** (335 = 135 seen + 200 unseen), one run per row, then the paired
comparison

```bash
python step4_evaluate.py --arm dat --rl_run dat --checkpoint valid --split test --seed 1
python step4_evaluate.py --arm selfclone --rl_run dat --split test --seed 1
python step4_evaluate.py --arm unsteered --split test --seed 1
python compare.py --runs unsteered selfclone_dat dat_dat --baseline unsteered
```

A run that dies can be restarted with the same `--run_name`: finished meetings are kept,
stage 1 continues after its last finished epoch, the RL (which calls no model) starts again.
A finished run refuses to be overwritten, and a run cannot be continued with other settings.
To train again on a buffer that exists (another `--alpha`, longer, ...):

```bash
python step2_rl.py --run_name dat_td3 --stages train --buffer_run dat --alpha 0
```

## What every step saves

Every run: `runs/<step>/<run_name>/config.json` (every setting, the dataset's name and sha256, the
split's checksum, the command), `log.txt`, `results.json`, `conversations.json`.

| step | conversations.json | results.json and the rest |
|---|---|---|
| 1 | the 720 unsteered meetings (arm `corpus`) and 10 valid meetings before and after the fit (`probe_unsteered`, `probe_selfclone`) | scores of the corpus; NLL of held-out utterances without a prefix, with the untrained planner's and with the clone's, for speech and settlements; length of the prefix against a word embedding; `planner/`; `clone_train_log.json`, `clone_eval_log.json`; `clone_loss.png fidelity.png action_norms.png probes.png` |
| 2 | the 2,880 buffer meetings (arm `buffer`) and the probes before and after the RL (`probe_selfclone`, `probe_dat`); every steered turn carries `dat` = {its action, the action's length, its distance from the clone} | `buffer.npz` (state, clone, action, reward, successor per chair action); rewards and how much of their variance is the scenario; the critic check; losses, Q values, how far the RL moved the action; `planner/`, `checkpoints/rl_stepN/`; `rl_train_log.json`, `rl_eval_log.json`; `buffer_rewards.png critic_check.png rl_loss.png q_values.png action_shift.png probes.png` |
| 3 | every row's 45 meetings | per row: Pass Rate, Solved, Content, Prov., turns (total, seen/unseen, per domain, per participant count), information metrics, behaviour, steering; paired comparison against the self-clone; the chosen checkpoint (`selected`); `checkpoints.png`, `paper_table.txt`, `turns.json`, plots |
| 4 | 335 meetings | as step 3 for one row; `compare.py` gives the paired differences with bootstrap intervals and sign tests |

## 1. What changed in the dataset, for this method

- A meeting has 5–7 participants and one chair who records a decision. The steered agent is
  the chair; the others are the same frozen model, unsteered, sampled as in every baseline.
- The chair acts 2–3 times per meeting (opening; a second turn in 418 of the 720 train
  scenarios; the settlement): 1,858 chair actions on train. The paper's dialogues have 3
  rounds.
- The score is the verifier's checks (content + provenance), not an LLM judge, so the RL
  reward is exact.
- The chair cannot reveal anything, and no needed fact is its own: steering can only change
  how it asks and how it settles.
- Split and protocol are the ones every baseline uses (train 720 / valid 45 / test 335).

## 2. What changed against the older implementation (`CSA/baselines/dat/`)

- Everything is rebuilt; the meeting, prompts and scoring are word for word the shared ones
  (`selftest.py` compares them with `common/` on all 1100 scenarios).
- Reward: one score at the end of the meeting, as in the paper (old: a per-turn reward
  shaped after EPO's).
- Planner: the authors' sizes, 4096 wide, SiLU (old: 512, ReLU).
- Self-clone corpus: 720 meetings, 10 epochs, best held-out NLL (old: 120 meetings, 3
  epochs). Buffer: 2,880 meetings (old: 400).
- TD3+BC with the released code's batch and learning rates and an unweighted critic (old:
  its own, 4,000 steps at 3e-4).
- W is the PCA of the word embeddings (old: fitted).
- The checkpoint is chosen on valid; conversations and results are saved at every step,
  training included.

## 3. Why this is faithful

- The model is frozen everywhere; only the planner is trained (the self-test checks that no
  parameter of the model receives a gradient).
- State: the last layer's hidden state at the last token of the **unsteered** prompt. Action:
  64 numbers. Prefix: 2 embeddings in front of the prompt.
- Self-cloning by the NLL of the model's own utterances (Eq. 5), every chair turn included.
- Buffer: the cloned action plus N(0, 0.25), the steered chair at temperature 0 while
  collecting (§6.1); reward only at the end of a dialogue.
- TD3+BC on that buffer with no model in the loop; the planner is the residual one of
  Appendix B: the clone frozen, a new head starting at zero.
- Rows: unsteered, self-clone, DAT (Table 1).

## 4. Is this the ideal DAT with only the dataset changed? Close — where it differs

| | here | the paper | why |
|---|---|---|---|
| buffer (D6, chosen) | 2,880 episodes, 4 per scenario | 10,000 | chosen: about a quarter of the cost. `--buffer_episodes 10000` is the paper's |
| W (D7, chosen) | the first 64 principal components of the word embeddings, one vector repeated twice, never trained | main text: fitted during self-cloning; Appendix A: PCA as a viable alternative | chosen. `--upmap selfclone` (step 1) is the main text's |
| self-cloning with a PCA W | the **planner** is still self-cloned, through the fixed W | Appendix A: PCA removes the need for the self-cloning step; the released code then starts from a random planner and a buffer of random directions | D6 (noise around the clone), D8 (a residual on the clone) and D11 (a self-clone row) all need a clone. This combination is neither the paper's main recipe nor the released code's |
| checkpoint (D9, chosen) | the best of 5 on valid | the last planner | chosen; `--checkpoint last` in step 4 gives the paper's |
| reward | the verifier's pass rate | an LLM judge's dialogue score | CSA has an exact scorer |
| model | Qwen3-8B | Llama-2-7B-chat | every baseline uses it |
| bound on the RL head | each action dimension moves at most 1.0 from the clone (`--max_delta`) | not stated | TD3 needs a bounded action; the target noise (0.2, clipped at 0.5) is in these units |
| action length | not normalised | not mentioned; the released code rescales every action to a fixed length | noise around an action of fixed length would not be the paper's buffer |
| critic loss | plain MSE | "a weighted MSE" in one sentence, the weights never given; the released code's is plain | — |
| what the paper leaves open | learning rates, batch, 750 steps, network sizes from the released code; α 2.5 from the TD3+BC paper | — | the released code's default is α = 0, without the BC term: `--alpha 0` |
| seeds (D12) | 1, paired by scenario | 4 | as every other baseline here |

## Decisions (as chosen)

| | decision | used here | switch for the other column |
|---|---|---|---|
| D1 | who is steered | **the chair** (default) | `--steer all` (step 1; not comparable) |
| D2 | reward | **pass rate at the end** (default) | `--reward shaped` (step 2) |
| D3 | settlement steered | **yes** (default) | `--plain_settlement` (step 1) |
| D4 | planner | **the authors' sizes** (default) | `--planner_hidden 512` |
| D5 | self-clone | **720 meetings, 10 epochs, best held-out** (default) | `--clone_epochs 100` |
| D6 | buffer | **2,880 episodes** (alternative) | `--buffer_episodes 10000` |
| D7 | W | **PCA** (alternative) | `--upmap selfclone` (step 1) |
| D8 | RL | **TD3+BC, α 2.5** (default) | `--alpha 0` |
| D9 | checkpoint | **best on valid** (alternative) | `--checkpoint last` (step 4) |
| D10 | test decoding | **sampled, as every baseline** (default) | `--chair_temperature 0` |
| D11 | rows | **unsteered, self-clone, DAT** (default) | a run with the other W is a fourth row |
| D12 | seeds | **1** (default) | `--seed` |

`N(0, 0.25)` is read as a standard deviation of 0.25 per dimension (the paper does not say
deviation or variance); `--explore_sigma 0.5` is the other reading.

## Findings to keep in mind when reading the results

- **F1. Leverage.** The chair speaks once or twice and settles. Two vectors in front of its
  prompt have to change what the *others* reveal to move the score much.
- **F2. A noisy reward.** The others are sampled, so part of a meeting's score is luck. Step 2
  reports how much of the variance lies between scenarios; what is left is the actions' effect
  *and* that luck.
- **F3. Can the critic see the action at all?** Before the real RL, step 2 trains a throw-away
  critic with 10% of the scenarios left out and reports its correlation with what those
  meetings earned, **within a scenario** (an easy scenario predicts a high score whatever the
  chair does). Near zero means the RL has nothing to follow, and DAT's difference from the
  self-clone is chance.
- **F4. The RL moves the planner whether or not there is anything to learn.** A simulation of
  step 2's training at its real sizes (4096-wide networks, ~7,000 synthetic transitions, the
  default learning rates), once with an effect of the action planted in the reward and once
  with none:

  | at critic step 600 | effect planted | no effect |
  |---|---|---|
  | how far the RL moved the action (the noise is 2.0 long) | 1.77 | 1.52 |
  | of that, along the direction that pays | 1.49 | -0.05 |
  | critic check, over all steps | 0.53 | 0.76 |
  | **critic check, within a scenario** | **0.25** | **-0.08** |

  So the default learning rates do work when there is a signal, the movement alone proves
  nothing, and only the within-scenario number tells the two apart. That number peaked at the
  first checkpoint (0.34 at step 150) while the distance kept growing to 2.60 at step 750,
  further than the buffer explored: a reason to choose the checkpoint on valid (D9). Step 2
  warns in both cases.
- **F5. The self-clone should equal the unsteered row.** Step 1 reports the NLL gap, step 3 and
  `compare.py` the score gap. With the PCA W the clone can only use 64 directions.
- **F6. A prefix can break the settlement's JSON.** Every step reports the settled rate and warns.
- **F7. A constant prefix is not a policy.** Every row reports the cosine between the actions of
  different meetings and warns near 1.
- **F8. The choice on valid is optimistic**: 5 checkpoints compared on 45 meetings. Report the
  test score; if no checkpoint beats the self-clone on valid, step 3 says so (the best
  checkpoint is still the DAT row).

## Cost (Qwen3-8B on one GPU)

| step | work |
|---|---|
| 1 corpus | 720 meetings, ~6,010 generations, 1,858 states |
| 1 fit | ~1,670 utterances × 10 epochs ≈ 16,700 forward-and-backward passes through the frozen model (gradient checkpointing; `--no_grad_checkpointing` if memory allows) |
| 2 buffer | 2,880 meetings, ~24,000 generations, ~7,400 states: the expensive part |
| 2 RL | minutes; no model (two runs of 750 steps on ~7,000 transitions) |
| 3 | 45 meetings × 7 rows |
| 4 | 335 meetings per row |

A served model (`api:...`) cannot be used: DAT reads hidden states and feeds embeddings.

## Files

| file | what |
|---|---|
| `step1_selfclone.py` … `step4_evaluate.py`, `compare.py` | the steps |
| `config.py` | every setting, its source (paper / released code / chosen decision) |
| `steering.py` | the frozen model: state, generation with a prefix, the clone loss; the steered chair; tiny and scripted stand-ins |
| `planner.py` | the clone, the RL head, W, the state statistics; PCA; saving and loading |
| `td3bc.py` | TD3+BC on a buffer; what the critic is worth |
| `episode.py` | one meeting with the chair steered, the utterances stage 1 clones, the rewards |
| `evaluate.py` | playing rows, probes, summaries, plots |
| `meeting.py prompts.py verifier.py data.py metrics.py info_metrics.py oracle.py runlog.py llm.py mock_llm.py` | the shared environment, copied |
| `selftest.py`, `smoke_test.py` | the checks |
