# Changes from the original baselines

Default settings. Reasons, and the flags that bring the paper's version back: `CHANGES_FROM_PAPERS.pdf`.

## All baselines

| | Original | Our implementation |
|---|---|---|
| Task | mostly two-party dialogue | 5–7 participants with private facts, one decision |
| Length | up to 20 turns (Sotopia-ToM 60) | 7–12 turns |
| Sharing information | free text | explicit reveal, at most one fact per turn, on a public record |
| Score | LLM judge (GPT-4 / GPT-4o) | the dataset's own checks on the decision |
| Model | Llama, Qwen2.5, Vicuna, GPT-4o | Qwen3-8B for every role (SOTOPIA-Ω's expert: Qwen3.5-9B) |
| Data | each paper's own | CSA: 720 train / 45 valid / 335 test |
| Seeds | up to 4 | 1 |

## PPDPP

| | Original | Our implementation |
|---|---|---|
| Return normalisation | inside each dialogue | over the last 500 returns, across meetings |
| Dialogue acts | one set per dataset | `ask`, `followup`, `share`, `decide` |
| Warm-start labels | human annotation | written by an LLM |
| Critic's question | was the user's goal reached? | does the decision reflect the relevant facts? |
| Other side | one simulated user | 4–6 simulated participants |
| Dropout at test time | on (released code) | off |

## EPO

| | Original | Our implementation |
|---|---|---|
| Reward of a key strategy | 1, even in a failed meeting | the meeting's score |
| Baseline | none | average of the scenario's 4 meetings is subtracted |
| Weight scaling | inside each meeting | over the whole training set |
| Tuning | full, lr 1e-6 | LoRA, lr chosen on valid (1e-5 or 1e-4) |
| Models | Llama-3-8B strategist, GPT-4o dialogue and judge | Qwen3-8B for all three |
| First-round strategies | GPT-4-Turbo | the untrained strategist |
| Who gets strategies | both parties | the chair only |

## Sotopia-ToM

| | Original | Our implementation |
|---|---|---|
| Privacy text | a list of items not to share | do not state unrecorded facts; do not reveal before the trigger |
| Channels | public and private | one public channel |
| Mental-state questions | what others know, want, think of me | the same, plus what would make them share |
| Belief state output | guaranteed JSON | JSON is repaired; if unreadable, the earlier state stays |
| Metrics | four scores from a GPT judge | information acquired and efficiency, from the record |

## SOTOPIA-Ω

| | Original | Our implementation |
|---|---|---|
| What picks the strategy | the expert's own rating | exact progress: needed facts on the record |
| Expert | 72B | Qwen3.5-9B |
| Slow thinking | steps spread over six or more turns | one hidden call with three steps |
| Strategies start | after six plain turns | after everyone has spoken once |
| Dialogues kept | the best attempt | every attempt that passes the filter |
| Training examples | every action | spoken turns, not the settlement |
| LoRA | rank 8, lr 5e-5 | rank 16, dropout 0.05, lr 1e-4 |

## Sotopia-RL

| | Original | Our implementation |
|---|---|---|
| Credit per utterance | GPT-4o gives 0–3 | computed from who revealed or asked for a needed fact |
| Training dialogues | played by GPT-4o | played by Qwen3-8B itself |
| Goal and knowledge scores | GPT-4o | measured from the checks and the record |
| Relationship score | GPT-4o | one Qwen3-8B judge call per meeting |
| Final decision | rewarded like any utterance | cloned, not rewarded |
| Behaviour cloning | 500 steps | 3 epochs, best held-out loss |
| GRPO | 2 epochs, 16 candidates | the same by default (**1 epoch if run with `--grpo_epochs 1`**) |
| Policy plays | one agent | every participant |
| Test decoding | sampled | greedy |
| Precision | 4-bit | bfloat16 |

## DAT

| | Original | Our implementation |
|---|---|---|
| Action-to-prefix matrix | learned in self-cloning, or PCA without self-cloning | PCA and self-cloning together |
| Exploration dialogues | 10,000 | 2,880 (4 per train scenario) |
| Checkpoint | the last | the best of five on valid |
| Reward | LLM judge | share of checks passed |
| Steered model | Llama-2-7B-chat | Qwen3-8B |
| Limit on the correction | not stated | at most 1.0 per number |

## Comparing rows

- **Only the chair changes:** PPDPP, EPO, DAT.
- **Every participant changes:** Sotopia-ToM, SOTOPIA-Ω, Sotopia-RL. Don't compare these directly with the first group.
