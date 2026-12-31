# Before vs after, stage by stage

**Before** = the original paper or its released code. **After** = our version on the CSA dataset, default settings.
**Bold** = the change that matters most. "Same" = kept as in the original.

## PPDPP: a small planner picks the chair's next move

| Stage | Before | After |
|---|---|---|
| 1. Training data | dialogues labelled by humans | 765 plain meetings, labelled by Qwen3-8B |
| 2. Warm start | RoBERTa-large on the labelled turns | same |
| 3. RL reward | an LLM critic asks if the user's goal was reached | an LLM critic asks if the decision reflects the relevant facts |
| 3. RL update | REINFORCE, returns normalised inside each dialogue | **REINFORCE, returns normalised across the last 500** |
| 4. Test | one simulated user, LLM-judged | 4–6 simulated participants, dataset checks |

## EPO: a second model writes a strategy before each turn

| Stage | Before | After |
|---|---|---|
| 1. Collect | first strategies from GPT-4-Turbo, for both parties | strategies from the untrained Qwen3-8B, for the chair only |
| 2. Judge | GPT-4o names the key strategies | Qwen3-8B names them |
| 2. Reward | 1 for a key strategy, even in a failed meeting | **the meeting's score, minus the average of the scenario's 4 meetings** |
| 3. Train | full tuning, lr 1e-6 | LoRA, lr 1e-5 or 1e-4 (chosen on valid) |
| 4. Test | GPT-4o plays the dialogue | Qwen3-8B plays the dialogue |

## Sotopia-ToM: prompting only, nothing is trained

| Part | Before | After |
|---|---|---|
| Arms | basic, chain of thought, coach, belief state | same, plus a control with no strategy |
| Privacy prompt | a list of items not to share | **do not state unrecorded facts; do not reveal before the trigger** |
| Belief state | what others know, want, think of me | the same, plus what would make them share |
| Channels | public and private | one public channel |
| Scoring | four scores from a GPT judge | dataset checks, plus information acquired and efficiency |

## SOTOPIA-Ω: a student learns from an expert that was given strategies

| Stage | Before | After |
|---|---|---|
| 1. Expert | 72B model | Qwen3.5-9B |
| 1. Choosing a strategy | the expert rates its own progress | **exact progress: needed facts on the record** |
| 1. When strategies start | after six plain turns | after everyone has spoken once |
| 1. Dialogues kept | the best attempt per scenario | every attempt that passes the filter |
| 2. Student training | every action; LoRA rank 8, lr 5e-5 | spoken turns only; LoRA rank 16, lr 1e-4 |
| 4. Test | GPT-4 judge | dataset checks |

## Sotopia-RL: reward each utterance, then train with GRPO

| Stage | Before | After |
|---|---|---|
| 1. Episodes | played by GPT-4o | played by Qwen3-8B itself |
| 1. Credit per utterance | GPT-4o gives 0–3 | **computed: who revealed or asked for a needed fact** |
| 1. Final decision | rewarded | not rewarded, only cloned |
| 2. Behaviour cloning | 500 steps | 3 epochs, best one kept |
| 2. Reward model | trained on the combined label | same settings |
| 2. GRPO | 2 epochs, 16 candidates | same by default (1 epoch if run with `--grpo_epochs 1`) |
| 4. Test | one agent, sampled replies | every participant, greedy replies |

## DAT: a planner steers a frozen model with two vectors

| Stage | Before | After |
|---|---|---|
| Steered model | Llama-2-7B-chat | Qwen3-8B |
| 1. Self-cloning | learns the action-to-prefix matrix (or uses PCA and skips this stage) | **PCA matrix, and self-cloning is still done** |
| 2. Exploration | 10,000 noisy dialogues | 2,880 noisy meetings |
| 2. RL reward | LLM judge | share of dataset checks passed |
| 3. Checkpoint | the last | the best of five on valid |

## The setting around all six

| | Before | After |
|---|---|---|
| Conversation | mostly two parties, up to 20 turns (Sotopia-ToM 60) | 5–7 participants, 7–12 turns |
| Information | shared in free text | revealed explicitly, at most one fact per turn |
| Models | GPT-4o, Llama, Qwen2.5, Vicuna | Qwen3-8B (SOTOPIA-Ω's expert: Qwen3.5-9B) |
| Success | LLM judge | the decision passes the dataset's checks |
