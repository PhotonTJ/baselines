# 8. DAT

*Dialogue Action Tokens: Steering Language Models in Goal-Directed Dialogue with a Multi-Turn
Planner* (Li, Wang, Viégas, Wattenberg, arXiv 2406.11978; code `likenneth/dialogue_action_token`).
Folder: `dat/`. Run from inside it.

## 8.1 The method

The language model is **never trained**. Before each chair turn a small planner reads the model's
hidden state and emits an action: 64 numbers. A fixed matrix W turns the action into two embeddings
placed in front of the chair's prompt. Stage 1 fits the planner so that this changes nothing. Stage
2 explores around that point and improves the planner with offline RL.

```flow
train: 1 Self-clone :: 720 plain meetings; fit the planner to reproduce the model
train: 2 Explore, then TD3+BC :: 2,880 noisy meetings; offline RL on a fixed buffer
run: 3 Choose :: 5 checkpoints on valid
eval: 4 Test :: 335 meetings
```

**One steered turn**

```flow
data: Chair's prompt :: tokens
run: Frozen Qwen3-8B :: last layer, last token: 4096 numbers
train: Planner :: clone + RL head, 64 numbers
run: W, 64 × 4096 :: fixed, one vector used twice
eval: 2 vectors + prompt :: the chair's reply
```

| part | shape | trained? |
|---|---|---|
| state s | 4096, the hidden state of the **unsteered** prompt | – |
| clone | 4096 → 4096 → 64 → 64, SiLU | stage 1, then frozen |
| RL head | 4096 → 4096 → 4096 → 64, SiLU, last layer starts at zero | stage 2 |
| W | the first 64 principal components of the token embeddings | never |

<div class="eq">
action = clone(s) + δ(s), &nbsp; |δ| ≤ 1.0 per dimension (a tanh bound)<br>
prefix = action · W, repeated twice
</div>

Because the head's last layer starts at zero, RL starts exactly at the clone.

## 8.2 Step 1 — self-cloning

1. Play the 720 train scenarios once, unsteered, at the shared sampling.
2. Collect the 1,858 chair actions: 1,138 spoken turns and 720 settlements. Rebuild the prompt each
   one answered.
3. Compute the state of each prompt. Store the mean and deviation for normalisation.
4. Compute W from the model's embedding matrix.
5. Hold out 10% of the scenarios. Train the clone to minimise the negative log-likelihood of the
   model's **own** utterance, given the prefix and the prompt. The gradient flows through the frozen
   model and the fixed W into the clone. AdamW, learning rate 1e-3, batch 16, linear decay, 10 epochs.
6. Keep the epoch with the lowest held-out loss.
7. Play 10 valid meetings without and with the cloned prefix.

```bash
python step1_selfclone.py --run_name selfclone --llm Qwen/Qwen3-8B --corpus_episodes 1 --upmap pca --action_dim 64 --n_prefix 2 --planner_hidden 4096 --clone_lr 1e-3 --clone_epochs 10 --clone_batch 16 --val_size 0.1 --temperature 0.8 --top_p 0.95 --top_k 20 --advisor_max_tokens 160 --chair_max_tokens 96 --settle_max_tokens 768 --probe_meetings 10 --seed 1
```

**Saves** `planner/`, `conversations.json`, `clone_train_log.json`, `clone_eval_log.json`,
`clone_loss.png`, `fidelity.png`, `action_norms.png`, `probes.png`.

**Check:** the held-out loss with the clone's prefix against no prefix. They should be close.

## 8.3 Step 2 — explore, then offline RL

**Collecting the buffer**

1. Play 2,880 train meetings, 4 per scenario. The chair decodes greedily. At each of its turns, play
   the clone's action plus noise: N(0, 0.25) in each of the 64 dimensions.
2. Store one row per chair action: state, clone's action, played action, reward, next row.
3. The reward is the meeting's pass rate on the last action and 0 on the others. About 7,000 rows.

**Checking that there is something to learn**

4. Train a throw-away critic with 10% of the scenarios left out. Report its correlation with what
   the unseen meetings earned, **within a scenario**. An easy scenario predicts a high score whatever
   the chair does; only the within-scenario part can guide the planner.

**TD3+BC** (`td3bc.py`), with no language model loaded

5. For 750 steps, sample 1,024 rows and update two critics (learning rate 1e-5):

<div class="eq">
a′ = clone(s′) + clip(δ<sub>target</sub>(s′) + clipped noise)<br>
y = r + 0.99 · min(Q′<sub>1</sub>, Q′<sub>2</sub>)(s′, a′), &nbsp; y = r on the last action<br>
critic loss = (Q<sub>1</sub>(s,a) − y)² + (Q<sub>2</sub>(s,a) − y)²
</div>

6. Every second step, update the RL head (learning rate 1e-6), then move the targets (τ 0.005):

<div class="eq">
actor loss = − λ · mean Q<sub>1</sub>(s, π(s)) + mean (π(s) − a)², &nbsp; λ = 2.5 ÷ mean |Q<sub>1</sub>|
</div>

7. Save a checkpoint every 150 steps: five in all. Play 10 valid meetings before and after.

```bash
python step2_rl.py --run_name dat --clone_run selfclone --buffer_episodes 2880 --explore_sigma 0.25 --collect_temperature 0 --reward pass_rate --alpha 2.5 --gamma 0.99 --tau 0.005 --policy_noise 0.2 --noise_clip 0.5 --policy_freq 2 --batch_size 1024 --critic_lr 1e-5 --actor_lr 1e-6 --rl_steps 750 --max_delta 1.0 --save_every 150 --critic_check 0.1 --probe_meetings 10 --seed 1
```

To train again on an existing buffer:

```bash
python step2_rl.py --run_name dat_td3 --stages train --buffer_run dat --alpha 0
```

**Saves** `buffer.npz`, `conversations.json` (each steered turn with its action, its length and its
distance from the clone), `planner/`, `checkpoints/rl_step*/`, `rl_train_log.json`,
`rl_eval_log.json`, `buffer_rewards.png`, `critic_check.png`, `rl_loss.png`, `q_values.png`,
`action_shift.png`, `probes.png`.

## 8.4 Step 3 — choose a checkpoint on valid

1. Play the 45 valid scenarios with 7 rows: unsteered, self-clone, and the five checkpoints.
2. Write the checkpoint with the best pass rate as `selected`. Say so if none beats the self-clone.

```bash
python step3_validate.py --rl_run dat --split valid --chair_temperature -1 --temperature 0.8 --top_p 0.95 --top_k 20 --seed 1
```

## 8.5 Step 4 — the test set

```bash
python step4_evaluate.py --arm dat --rl_run dat --checkpoint valid --split test --seed 1
python step4_evaluate.py --arm selfclone --rl_run dat --split test --seed 1
python step4_evaluate.py --arm unsteered --split test --seed 1
python compare.py --runs unsteered selfclone_dat dat_dat --baseline unsteered
```

| row | `--arm` | isolates |
|---|---|---|
| **DAT** | `dat` | the method |
| self-clone | `selfclone` | the prefix with no RL. Should equal unsteered |
| unsteered (the control) | `unsteered` | – |

## 8.6 Does the RL follow a real signal?

Step 2's training was simulated at its real sizes on about 7,000 synthetic rows: once with an effect
of the action planted in the reward, once with none.

| at critic step 600 | effect planted | no effect |
|---|---|---|
| distance the RL moved the action (the noise is 2.0 long) | 1.77 | 1.52 |
| of that, along the direction that pays | 1.49 | −0.05 |
| critic correlation, over all rows | 0.53 | 0.76 |
| **critic correlation, within a scenario** | **0.25** | **−0.08** |

**The planner moves either way, so movement proves nothing.** Only the within-scenario correlation
tells the two cases apart. It peaked at 0.34 at the first checkpoint (step 150), while the action
kept drifting to 2.60 by step 750, further than the buffer explored. That is a reason to choose the
checkpoint on valid.

## 8.7 Decisions

| | decision | used here | switch |
|---|---|---|---|
| D1 | who is steered | the chair | `--steer all` |
| D2 | reward | pass rate at the end | `--reward shaped` |
| D3 | settlement steered | yes | `--plain_settlement` |
| D4 | planner | the authors' sizes | `--planner_hidden 512` |
| D5 | self-clone | 720 meetings, 10 epochs, best held-out | `--clone_epochs 100` |
| D6 | buffer | **2,880 episodes** | `--buffer_episodes 10000` (the paper's) |
| D7 | W | **PCA** | `--upmap selfclone` (the paper's main text) |
| D8 | RL | TD3+BC, α 2.5 | `--alpha 0` |
| D9 | checkpoint | **best on valid** | `--checkpoint last` (the paper's) |
| D10 | test decoding | sampled, as the shared setting | `--chair_temperature 0` |
| D11 | rows | unsteered, self-clone, DAT | – |
| D12 | seeds | 1 | `--seed` |

Bold marks the alternatives you chose.

## 8.8 Is this DAT?

Close. The frozen model, the state, the 64-dimensional action, the two-embedding prefix, the
self-cloning loss, the exploration noise, the end-of-dialogue reward and the residual planner are the
paper's.

**Deviations to report**

1. **PCA with self-cloning.** With a PCA W the paper says stage 1 is not needed, and the released
   code then starts from a random planner. Here the planner is still self-cloned, through the fixed
   W, because D6, D8 and D11 all need a clone. This combination is **neither the paper's main recipe
   nor the released code's**.
2. 2,880 buffer episodes instead of 10,000.
3. The checkpoint is chosen on valid.
4. An exact scorer instead of an LLM judge; Qwen3-8B instead of Llama-2-7B-chat.
5. "N(0, 0.25)" is read as a standard deviation of 0.25. `--explore_sigma 0.5` is the other reading.

**Against the older implementation:** one reward at the end instead of a per-turn one; the authors'
planner sizes; 720 cloning meetings instead of 120; 2,880 buffer meetings instead of 400; the
released code's batch size and learning rates.

## 8.9 What to expect

- **Limited leverage.** The chair speaks once or twice and settles. Two vectors have to change what
  the others reveal.
- **A noisy reward.** The others are sampled, so part of each score is luck.
- **A prefix can break the settlement's JSON.** Every step reports the settled rate and warns.
- **A constant prefix is not a policy.** Every row reports how similar the actions of different
  meetings are, and warns near 1.
- **Cost:** the buffer dominates: 2,880 meetings, about 24,000 generations. The cloning fit is about
  16,700 forward-and-backward passes. The RL itself takes minutes.
- **No served model:** DAT reads hidden states and feeds embeddings, so `api:` cannot be used.
- **Not tested:** Qwen3-8B itself. The PyTorch code has run on a small random model.
