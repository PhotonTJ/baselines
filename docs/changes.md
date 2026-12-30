# What we changed from the original papers

Six baselines, re-implemented on the CSA dataset. For each one: what the paper does, what we do
instead, and why. Written from the code as it stands on {{date}}. No baseline has been run with a
real model yet, so there are no results here.

Every change has one of three reasons:

| reason | meaning |
|---|---|
| **data** | a CSA meeting does not have what the paper's method needs, or has something better |
| **setup** | one model and one budget for all baselines |
| **choice** | the paper's version was possible; we decided otherwise. Where the table names a flag, it brings the paper's version back |

## 1. The short version

| baseline | core idea kept? | the change that matters most | who is changed by default |
|---|---|---|---|
| **PPDPP** | yes | returns are normalised across meetings, not inside one | the chair |
| **EPO** | yes | the weighting rule: score-based, with a baseline, so weights can be negative | the chair |
| **Sotopia-ToM** | yes, the prompts are the paper's | no private channel and nothing forbidden to share, so the privacy text has a new meaning | everyone |
| **SOTOPIA-Ω** | yes | the strategy is chosen from exact progress, not from the expert's rating; the expert is small | everyone |
| **Sotopia-RL** | yes | credit per utterance is computed from the record, not judged by GPT-4o | everyone |
| **DAT** | yes | fixed PCA matrix together with self-cloning, a mix the paper does not use | the chair |

> **Two groups of rows.** PPDPP, EPO and DAT change only the chair. Sotopia-ToM, SOTOPIA-Ω and
> Sotopia-RL change every participant. Rows from the two groups are not
> comparable, because the second group also changes the people the chair talks to. `--who chair`
> gives the comparable row (SOTOPIA-Ω and Sotopia-RL also need `--student_temperature -1`).

## 2. Changes that apply to every baseline

| | the papers | here | reason |
|---|---|---|---|
| **task** | mostly two parties: negotiation, support, tutoring, social goals | 5–7 participants, one decision. Each holds private facts and gives one up only when its trigger comes up | data |
| **length** | up to 20 turns, in Sotopia-ToM 60 | 7–12 turns. The chair speaks once or twice, then records the decision | data |
| **how information is shared** | free text | an explicit `reveal`, at most one fact per turn. The fact's exact text goes on a public record | data |
| **score** | an LLM judge, usually GPT-4 or GPT-4o | the dataset's own checks on the decision: share passed, and share of meetings with all passed | data |
| **models** | different in each paper: Llama, Qwen2.5, Vicuna, GPT-4o | Qwen3-8B for every role, thinking off. One exception: SOTOPIA-Ω's expert is Qwen3.5-9B. No API | setup |
| **data split** | each paper's own | 720 train, 45 valid, 335 test (135 seen domains, 200 unseen) | data |
| **seeds** | up to 4 | 1, compared scenario by scenario | setup |

**The consequence for all six:** most of these methods were designed for longer dialogues. With one or two
free chair turns there is little for any of them to plan, so small gaps to the control are likely.

## 3. PPDPP

*Deng et al., ICLR 2024.* A small classifier picks a dialogue act for each turn, and a frozen LLM
turns it into words. It is trained on labelled turns, then by REINFORCE against an LLM critic.

**Kept:** RoBERTa-large planner and its input, supervised warm start, REINFORCE, the critic sampled
10 times, greedy acts at test time, all learning rates and lengths.

| | paper | here | reason |
|---|---|---|---|
| **return normalisation** | inside each dialogue | over the last 500 returns, across meetings. With two decisions the paper's version always gives −0.707 and +0.707, whatever happened | choice: `--return_norm episode` |
| act set | one per dataset | `ask`, `followup`, `share`, `decide` | data |
| labels for the warm start | human annotation | an LLM names the act | data |
| the critic's question | was the user's goal reached? | does the decision reflect the facts that bear on it? The critic sees those facts | data |
| reward before a decision | depends on the task | −0.1, the paper's bargaining value | data |
| the other side | one simulated user | 4–6 simulated participants | data |
| dropout at test time | left on in the released code | off, so that "greedy" is greedy | choice |

## 4. EPO

*Liu et al., ACL 2025.* A second LLM, the strategist, writes a short strategy before each turn. A
judge says which strategies mattered, and those are made more likely.

**Kept:** free-text strategies of at most 10 words, the strategist's and the judge's prompts, the
sentence that hands over the strategy, discount 0.99, the loss, 3 epochs at batch 32.

| | paper / released code | here | reason |
|---|---|---|---|
| **reward of a strategy the judge names** | 1, even in a failed meeting | the meeting's score | choice: `--judge_reward one` |
| **baseline** | none, so weights are never negative | the average of the same scenario's 4 meetings is subtracted: worse meetings are pushed down | choice: `--advantage_baseline none` |
| **scaling of the weights** | inside each meeting | over the whole set. Inside a meeting, one with 20% and one with 90% of checks passed can get the same weights | choice: `--advantage_norm trajectory` |
| tuning | full, learning rate 1e-6 | LoRA, rate chosen on valid from 1e-5 and 1e-4 | choice: `--tuning full --lr 1e-6` |
| models | Llama-3-8B strategist, GPT-4o dialogue and judge | Qwen3-8B for all three | setup |
| first-round strategies | written by GPT-4-Turbo | written by the untrained strategist | setup |
| who gets strategies | both parties | the chair | choice |

With the first three flags together, the weights are exactly the authors'. The self-test compares
them with the released code on 2,000 cases.

## 5. Sotopia-ToM

*Yashwanth YS et al., 2026.* Compares ways of prompting agents that hold private knowledge: basic,
chain of thought, a coach, and a belief state about the others. Nothing is trained.

**Kept:** all four strategies, the paper's printed prompts, every participant prompted, a coach
without memory, the four-part belief state and its update rule.

The prompts differ from the printed ones by 40 listed edits, and a test checks that no other word
differs.

| | paper | here | reason |
|---|---|---|---|
| **privacy** | a list of items an agent must not share | nothing is forbidden, so the text now says: the chair must not state as fact what is not on the record, and others must not reveal a fact before its trigger is met | data; `--privacy drop` removes it |
| channels | public and private messages | one public channel | data |
| **mental-state questions** | what others know, want, and think of me | one more: what would make them bring up what they still hold | choice: `--no_trigger_line` |
| objective | stated for each agent | one sentence per role added | data |
| belief state output | guaranteed JSON | JSON is read and repaired. If unreadable, the earlier state stays | setup |
| metrics | four scores from a GPT judge | information acquired and efficiency, read off the record. The privacy score has no meaning here | data |

## 6. SOTOPIA-Ω

*Zhang et al., ACL 2025.* An expert model plays the scenarios against itself. When progress is poor
it gets a strategy, either one sentence or a slow-thinking step. Good dialogues train a small student that
never sees the strategy.

**Kept:** the three strategies, the thresholds that choose between them (7.5 and 8.5), up to 4 attempts per
scenario, the filter's two bars, plain prompts for training and testing.

| | paper | here | reason |
|---|---|---|---|
| **what chooses the strategy** | the expert rates the dialogue | exact progress: needed facts on the record. This uses the answer key, on train scenarios only | choice: `--signal rating` |
| **expert** | 72B, for a 7–8B student | Qwen3.5-9B, for an 8B student | setup |
| slow thinking | negotiation steps spread over six or more turns | one hidden call with three steps: what is needed, who may hold it, a draft | data |
| start of injection | after six plain turns | after everyone has spoken once. Only 18% of spoken turns can then get a strategy | data; `--rate_from opening` starts earlier |
| dialogues kept | the best attempt | every attempt that passes the filter | choice: `--keep best` |
| training examples | every action | spoken turns, not the settlement | choice: `--corpus_actions all` |
| LoRA | rank 8, rate 5e-5 | rank 16, dropout 0.05, rate 1e-4 | choice: `--lora_r 8 --lora_alpha 16 --lora_dropout 0 --lr 5e-5` |
| evaluation | GPT-4 judge and a diversity score | the checks and the same diversity score | data |

Because the expert is hardly larger than the student, compare Ω with the **Raw** control (same expert,
no strategies). Ω against the untrained model also contains plain copying of the expert.

## 7. Sotopia-RL

*Yu, Qi et al., 2025.* Each dialogue is scored on several dimensions, and each utterance gets a share
of each score. A reward model learns these labels, and the policy is improved with GRPO.

**Kept:** reward = dialogue score × share, three dimensions with equal weights and a goal-only row,
the reward model's settings, cloning before RL, GRPO with 16 candidates.

| | paper | here | reason |
|---|---|---|---|
| **credit per utterance** | GPT-4o reads the dialogue and gives 0–3 | computed: a needed fact credits the turn that revealed it and the chair's request before it | choice: `--attribution llm` |
| **who plays the training dialogues** | GPT-4o | Qwen3-8B itself. Cloning then copies the model's own behaviour, so the cloning row may hardly move | choice: `--episode_llm Qwen/Qwen3.5-9B` gives a different expert |
| goal and knowledge scores | GPT-4o | measured from the checks and the record | data |
| relationship score | GPT-4o | one Qwen3-8B judge call per meeting | setup |
| the decision itself | every utterance is rewarded | cloned, but not rewarded | choice: `--label_settlement` |
| cloning | 500 steps | 3 epochs, best held-out loss | choice: `--bc_steps 500` |
| who the policy plays at test time | one agent, with a fixed partner | every participant | choice: `--who chair` changes one agent only |
| test decoding | sampled | greedy | choice: `--student_temperature -1` |
| precision | 4-bit | bfloat16 | setup |

## 8. DAT

*Li et al., 2024.* The language model stays frozen. A small planner puts two vectors in front of the
prompt. It first learns to change nothing (self-cloning), then improves by offline RL on noisy dialogues.

**Kept:** the frozen model, the planner's input, 64-number action and two-vector prefix, the
self-cloning loss, noise 0.25, reward only at the end, the planner built as clone plus correction.

| | paper | here | reason |
|---|---|---|---|
| **matrix from action to prefix** | learned during self-cloning; PCA is an alternative that skips self-cloning | PCA, **and** the planner is still self-cloned. This mix is neither the paper's recipe nor the released code's | choice: `--upmap selfclone` |
| **exploration dialogues** | 10,000 | 2,880, 4 per train scenario | choice: `--buffer_episodes 10000` |
| checkpoint | the last | the best of five on valid | choice: `--checkpoint last` |
| reward | an LLM judge | share of checks passed | data |
| steered model | Llama-2-7B-chat | Qwen3-8B | setup |
| limit on the correction | not stated | at most 1.0 per number | choice: `--max_delta` sets it |

## 9. What to state in our paper

1. **Name the environment.** All six run on CSA meetings with our scorer, so no number can be set next
   to a number from the original papers.
2. **Name these deviations,** because they change the method itself: EPO's weighting rule; PPDPP's
   normalisation; SOTOPIA-Ω's exact signal and small expert; Sotopia-RL's computed credit and
   self-played dialogues; DAT's PCA with self-cloning and smaller buffer.
3. **Say that the answer key helps some methods in training.** PPDPP's critic sees the relevant facts,
   SOTOPIA-Ω picks strategies with them, and Sotopia-RL computes credit from them. This happens on
   train scenarios, and in PPDPP also on valid to choose the checkpoint. No participant ever sees the
   key.
4. **Compare each method with its own control,** run with the same settings, and keep the two groups of
   rows from section 1 apart.
5. **One seed** shows differences between scenarios, not between training runs.
