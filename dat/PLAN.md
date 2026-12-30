# DAT on the new CSA dataset: plan

> Written for the previous version of the dataset (commit `448233552979`: train 675, test 380).
> The code now uses `data_new.zip` (train 720, valid 45, test 335). Dataset facts, counts and
> costs below are the old ones; the current ones are in `README.md`.
> A turn may now reveal one fact (`--max_reveals_per_turn 1`), as in the main environment.

> **Status: implemented (2026-12-11).** Chosen: the alternative column for **D6** (2,700
> buffer episodes), **D7** (PCA up-mapping) and **D9** (RL checkpoint with the best valid pass
> rate); the default column for D1-D5, D8, D10-D12. The commands, values and rows as built are
> in [README.md](README.md); the text below is the plan as it was approved, so its step-2
> command, `W` and checkpoint rows still show the defaults that were not chosen.

DAT: Li, Wang, Viégas, Wattenberg, *Dialogue Action Tokens: Steering Language Models in
Goal-Directed Dialogue with a Multi-Turn Planner*, arXiv 2406.11978 (v1; ICLR 2025
submission). Code: `likenneth/dialogue_action_token` (MIT).

Sources read for this plan:

- the paper (v1, full text with Appendices A–E): method (§4, Eqs. 1–3), self-cloning
  (§5.1, Eqs. 4–5), offline RL (§5.2, Eqs. 6–7), Sotopia (§6, Tables 1–2), red teaming
  (§7, Table 3), the PCA up-mapping (App. A), the RL tricks (App. B, Eqs. 8–9), the
  ablations (App. C);
- the authors' code: `dat/td3.py`, `dat/bc.py`, `dat/ControlLLM.py`, `envs/redteam_env.py`,
  the README's commands;
- the old implementation `CSA/baselines/dat/` and its results;
- this project's `sotopia_rl/` (self-contained environment, runlog, probes, smoke test).

Dataset: `anusa-saha/Coevolving_Social_Agents_Pipeline/new_dataset`, commit
`448233552979`, 1100 scenarios, same files and split as the other baselines.

## What DAT is, in one paragraph

The language model is **never trained**. Before each turn of the steered agent, a small
planner reads one vector, the frozen model's last-layer hidden state at the last token of
the (unsteered) prompt, and outputs a low-dimensional action `a ∈ R^64`. A matrix `W`
maps it to `L = 2` continuous embeddings that are put **in front of** the prompt's token
embeddings; the frozen model then generates as usual. Stage 1, **self-cloning**: on
dialogues the unsteered model played, fit the planner and `W` so that the prefixed model
reproduces the model's own utterances (NLL, Eq. 5): the prefix then starts as "do what you
would have done". Stage 2, **offline RL**: freeze `W`; play many episodes with the
self-cloned action plus Gaussian noise `N(0, 0.25)` (the steered model at temperature 0),
store (state, action, reward, next state), and train the planner with TD3+BC on that
buffer without touching a model. The reward in Sotopia is the judge's end-of-dialogue
score. Rows: unsteered, self-clone (must equal unsteered), DAT.

Paper numbers (Sotopia, 3 rounds, Llama-2-7B-chat steered, partner the same model):
unsteered 3.24, self-clone 3.24, DAT 3.59, GPT-4 3.53 (Table 1).

## Proposed layout

Self-contained like `sotopia_rl/`: own copy of the data, split, meeting rules, verifier,
metrics and runlog, with the parity self-test against `common/`.

```
dat/
  data/ data.py verifier.py oracle.py meeting.py prompts.py metrics.py info_metrics.py
  runlog.py llm.py mock_llm.py compare.py evaluate.py config.py
  steering.py          the frozen model: state(), generate(prefix), clone NLL; tiny and
                       scripted stand-ins
  planner.py           pi_phi, W, the residual RL head (App. B), the state statistics
  td3bc.py             TD3+BC on a buffer (no model loaded)
  episode.py           one meeting with the chair steered; records state, action, reward
  step1_selfclone.py   STEP 1  unsteered episodes on train -> fit planner + W (Eq. 5)
  step2_rl.py          STEP 2  collect the buffer around the clone -> TD3+BC
  step3_validate.py    STEP 3  unsteered, self-clone, DAT (and RL checkpoints) on valid
  step4_evaluate.py    STEP 4  one row on the full test set
  selftest.py smoke_test.py README.md requirements.txt
```

Steps 3–4 and the episode code run on the laptop with the scripted model; the steering
code (prefix generation, NLL through the frozen model, state extraction) and TD3+BC are
PyTorch and are tested on the training machine by `smoke_test.py` (`--llm tiny`).

## 1. Changes to the dataset (what matters for DAT)

| | old CSA (`CSA/baselines/dat/`) | new CSA |
|---|---|---|
| scenarios | 550 (11 × 50), split 363 / 33 / 154 | 1100 (11 × 100), split 675 / 45 / 380 (180 seen + 200 unseen) |
| participants | 3–5 | 5, 6 or 7 |
| what counts as revealed | a detector reading the speech (threshold 0.35) | an explicit `reveal` of the speaker's own fact |
| the chair's actions in a meeting | ~3 | opening (675), a second turn when the cap allows (395 of 675), the settlement (675): **2–3 per meeting**, 1,745 on train |
| reward available | verifier + decisive facts | the same: the verifier's checks, `decisive_facts`, the needed facts |
| model | Qwen2.5-7B-Instruct (d = 3584) | Qwen3-8B (d = 4096), thinking off |

What this means for DAT: an episode has 2–3 steered steps, close to the paper's 3 rounds.
The other participants are the "partner": unsteered Qwen3-8B, sampled as in every
baseline. Their reveals depend on what the chair asks and on luck, so one episode's score
is noisy (finding F2).

## 2. Changes to the older implementation

| | old build | planned |
|---|---|---|
| layout | four scripts on the shared `csa_core` | self-contained, four steps, `runs/<step>/<run>/` with config, log, results, conversations, plots at every step |
| reward | a per-turn shaped reward copied from EPO's verifier PRM (use / pool / close weights, leak and hallucination penalties, a 0.6 "done" threshold) | the paper's form: one end-of-episode score, the verifier's pass rate (D2); the shaped per-turn reward as a switch |
| planner | 2-layer MLP, hidden 512, ReLU | the authors' code: 4096 → 4096 → 4096 → 64, SiLU (D4) |
| self-clone corpus | 120 episodes, 3 epochs, lr 1e-4 | one unsteered episode per train scenario (675; 1,745 chair actions), the code's 10 epochs, lr 1e-3, batch 16, lowest held-out NLL (D5) |
| buffer | 400 episodes (1,669 transitions) | the paper's 10,000 episodes (~26,000 transitions) (D6) |
| TD3+BC | 4,000 steps, batch 256, lr 3e-4, α 2.5, reward-weighted critic ×2 | TD3+BC as named in the paper with CORL's α 2.5; the code's batch 1024, critic lr 1e-5, actor lr 1e-6; unweighted critic (as the code) (D7, D8) |
| evaluation | greedy | the shared sampled settings (D10) |
| settlement | steered | steered: "at each turn taken by Q" (D3) |

Old results (550 scenarios, test 154): unsteered 0.419, self-clone 0.433, DAT 0.426 pass
rate; the RL head moved the action norm 1.98 → 3.97 without moving the score.

## 3. Why this is faithful

- The model is frozen everywhere; the only parameters are the planner and `W`.
- State = last-layer, last-token hidden state of the **unsteered** chat-templated prompt
  (paper Fig. 2; code `hidden_states[-1][:, -1, :]`); action `d' = 64`, `L = 2` prefix
  embeddings at the start of the input (the paper's Sotopia values).
- Self-cloning by Eq. 5 on the model's own episodes; `W` frozen afterwards.
- Buffer around the self-cloned action with `N(0, 0.25)`, the steered model at
  temperature 0 while collecting (§6.1); TD3+BC on the buffer, no model in the loop; the
  residual planner of App. B (`a = pi_phi(s) + pi_phi'((s − mu)/(sigma + eps))`, `pi_phi`
  frozen, the new head zero at the start).
- Reward at the end of the episode from the environment's own scorer, as Sotopia's judge
  score (here: exact, not judged).
- Rows: unsteered, self-clone, DAT (Table 1), one checkpoint for the two steered rows.

## 4. Is this the ideal DAT with only the dataset changed?

Close. Where it is not:

| | here | the paper | why |
|---|---|---|---|
| model | Qwen3-8B for every participant | Llama-2-7B-chat steered and partner | every baseline uses Qwen3-8B |
| reward | the verifier's pass rate at the end | GPT-3.5 (train) / GPT-4 (eval) judge, 7 dimensions aggregated | CSA has an exact scorer; the judge's other dimensions have no counterpart in a cooperative meeting |
| partner | 4–6 participants | one | the task is a meeting; only the chair is steered (D1) |
| hyperparameters the paper does not state | taken from the authors' code (planner sizes, lr, batch, steps) or CORL's TD3+BC (α 2.5, γ 0.99, τ 0.005, policy noise 0.2, clip 0.5, delay 2) | — | the code's default α is 0 (pure TD3); the paper says TD3+BC |
| seeds | 1, paired by scenario (D12) | 4 seeds, 50 evaluations | as every other baseline here |

## Findings so far (before any code)

- **F1. Leverage.** The chair speaks 1–2 times and settles. DAT can change how the chair
  asks and how it settles, never what the others reveal; whether two prefix embeddings
  can buy more reveals is the question this row answers.
- **F2. Noisy reward.** The others are sampled, so one episode's pass rate is partly luck.
  The buffer is the paper's size (10,000 episodes, ~15 per train scenario), which averages
  much of it out; the old build's 400 episodes could not.
- **F3. The settlement is a steered action.** A prefix in front of the settlement prompt
  can break the JSON. Step 2 and every row report the settled rate; D3 can leave the
  settlement unsteered.
- **F4. Self-clone must equal unsteered.** Step 1 reports the held-out NLL with and without
  the prefix, and step 3 plays both rows; a gap means the clone is doing something it was
  not asked to (the old build's self-clone was +0.014 over unsteered).
- **F5. A constant prefix is not a policy.** Every row reports the action norm and the
  turn-to-turn cosine of the actions; the RL report gives how far the RL head moved.
- **F6. The last token of a Qwen3 prompt is template text** (`<|im_start|>assistant\n` and
  the empty think block). Its hidden state still sees the whole prompt, as `[/INST]` does
  for Llama-2; the paper and code read the same position.
- **F7. Paper against the released code.** (a) the paper's TD3+BC vs the code's default
  α = 0 (no BC term); (b) self-cloned `W` in the paper vs PCA `W` (App. A) as the code's
  default; (c) exploration `N(0, 0.25)` around the clone vs the code's 0.1 and, without a
  loaded actor, random directions; (d) the residual planner (App. B Eq. 8) and the
  weighted critic MSE are not in the code read; (e) the code L2-normalises the action to
  1.0, the paper does not mention it; (f) the code trains one red-team planner per query.
  Planned: the paper where it is explicit, the code where the paper is silent.
- **F8. Cost.** Step 1: 675 episodes (~5,650 generations) + ~17,500 forward-and-backward
  passes through the frozen 8B (1,745 actions × 10 epochs; gradient checkpointing). Step 2:
  10,000 episodes (~84,000 generations + ~26,000 state forwards): the expensive part, on
  one GPU roughly 2–3 days; TD3+BC itself takes minutes and loads no model.

## The four commands (as planned)

Run from inside `dat/`. Every value shown would be the default.

**1. Self-clone**

```bash
python step1_selfclone.py --run_name selfclone --llm Qwen/Qwen3-8B --corpus_episodes 1 --action_dim 64 --n_prefix 2 --planner_hidden 4096 --clone_lr 1e-3 --clone_epochs 10 --clone_batch 16 --val_size 0.1 --temperature 0.8 --top_p 0.95 --top_k 20 --probe_meetings 10 --seed 1
```

Saves `planner/` (pi_phi, W, state mean/std), `conversations.json` (the corpus episodes
and the probe meetings: unsteered and self-cloned), `results.json` (corpus counts, NLL
with and without the prefix on held-out actions before and after, the probe scores),
`clone_loss.png`, `fidelity.png`, `action_norms.png`.

**2. Offline RL**

```bash
python step2_rl.py --run_name dat --clone_run selfclone --buffer_episodes 10000 --explore_sigma 0.25 --collect_temperature 0 --reward pass_rate --gamma 0.99 --alpha 2.5 --tau 0.005 --policy_noise 0.2 --noise_clip 0.5 --policy_freq 2 --batch_size 1024 --critic_lr 1e-5 --actor_lr 1e-6 --rl_steps 750 --probe_meetings 10 --seed 1
```

Saves `buffer.npz`, `conversations.json` (the buffer episodes and the probe meetings),
`planner/` (with the RL head), `results.json` (reward distribution, transitions, TD3+BC
losses, Q values, how far the actions moved, probe scores), `rl_loss.png`, `q_values.png`,
`buffer_rewards.png`, `action_shift.png`. `--stages collect,train` runs either half.

**3. Valid**

```bash
python step3_validate.py --rl_run dat --split valid --seed 1
```

Rows unsteered, self-clone, DAT on the 45 valid scenarios; paired comparison.

**4. Test**

```bash
python step4_evaluate.py --arm dat --rl_run dat --split test --seed 1
python step4_evaluate.py --arm selfclone --rl_run dat --split test --seed 1
python step4_evaluate.py --arm unsteered --split test --seed 1
python compare.py --runs unsteered selfclone_dat dat_dat --baseline unsteered
```

## Decisions

| | decision | default (recommended) | alternative |
|---|---|---|---|
| **D1** | who is steered | the chair only (the paper steers one agent; comparable with PPDPP, EPO, ETO) | every participant, one planner (not comparable; the paper never steers both sides) |
| **D2** | reward | the paper's form: one reward at the end of the episode = the verifier's pass rate; 0 on earlier steps | per-step shaped reward: needed facts revealed after each chair turn + pass rate at the end (old build's idea; not the paper's) |
| **D3** | is the settlement steered | yes: every turn of the chair ("at each turn taken by Q") | no: the settlement is unsteered (protects the JSON) |
| **D4** | planner | the authors' code: 4096 → 4096 → 4096 → 64, SiLU; self-clone head as `Actor_BC`, `W` a linear map 64 → 2 × 4096 | the old build's 2-layer MLP, hidden 512 |
| **D5** | self-clone | 1 unsteered episode per train scenario (1,745 chair actions), the code's defaults: lr 1e-3, 10 epochs, batch 16 (1 × 16 accumulation), linear decay; lowest held-out NLL | the README's 100 epochs (≈ 175,000 backward passes through the 8B) |
| **D6** | buffer | the paper's 10,000 episodes, ~15 per train scenario, `N(0, 0.25)` around the clone, chair at temperature 0 | 2,700 episodes (4 per scenario; ~¼ of the cost) |
| **D7** | `W` | self-cloned (paper's main method) | PCA of the embedding matrix (App. A; the code's default); skips fitting `W` |
| **D8** | TD3+BC | CORL's TD3+BC: α 2.5, γ 0.99, τ 0.005, policy noise 0.2, clip 0.5, actor every 2 steps; the code's batch 1024, critic lr 1e-5, actor lr 1e-6, 750 critic steps; residual head (App. B); unweighted critic MSE | the code's α 0 (pure TD3, no BC term) |
| **D9** | which checkpoint | the last (the paper) | the RL checkpoint with the best valid pass rate (step 3 plays every `--save_every`) |
| **D10** | test decoding | the shared settings for everyone (0.8 / 0.95 / 20) | the chair greedy |
| **D11** | rows | unsteered, self-clone, DAT (Table 1) | also DAT with PCA `W` (App. A) as a fourth row |
| **D12** | seeds | 1, paired comparison | 3 per row |

Shared settings, unchanged: the split, `Qwen/Qwen3-8B`, the turn protocol, no limit on
reveals per turn.

## Implementation order once approved

1. Copy the environment from `sotopia_rl/`; parity self-test against `common/`.
2. `steering.py` (prefix generation via `inputs_embeds`, state, clone NLL; tiny and
   scripted stand-ins), `planner.py`, `td3bc.py`; self-tests (the state is read from the
   unsteered prompt; the clone NLL is the target tokens only; TD3+BC on a toy buffer moves
   toward the rewarded action).
3. `episode.py`, steps 1–4, `compare.py`, conversations and results at every step.
4. Self-test, smoke test, README.
