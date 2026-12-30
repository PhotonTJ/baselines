# 1. Overview

This document describes how the six baselines in `new_baselines/` are implemented on the
new CSA dataset: what each one does, in which order, with which code, settings and
commands, what it saves, and where it departs from its paper. It is written from the code
as it stands on {{date}}.

## 1.1 The six baselines

| # | baseline | source | what it changes | what is trained |
|---|---|---|---|---|
| 1 | **PPDPP** | Deng et al., ICLR 2024 | a planner picks a dialogue act for the chair | RoBERTa-large classifier (supervised, then REINFORCE) |
| 2 | **EPO** | Liu et al., ACL 2025 | a second LLM writes a short strategy for the chair | the strategist (LoRA, reward-weighted likelihood) |
| 3 | **Sotopia-ToM** | Yashwanth YS et al., 2026 | prompts: reasoning, a coach, or a belief state | nothing |
| 4 | **SOTOPIA-Ω** | Zhang et al., ACL 2025 | a student copies a strategy-injected expert | the student (LoRA, supervised) |
| 5 | **Sotopia-RL** | Yu, Qi et al., 2025 | per-utterance rewards, then RL | policy and reward model (LoRA: cloning, MSE, GRPO) |
| 6 | **DAT** | Li et al., 2024 | two steering vectors in front of the chair's prompt | a small planner (self-cloning, then offline TD3+BC) |

## 1.2 How every baseline is built

Each baseline follows the same workflow, so that they can be read and compared side by side.

1. **Plan first.** `PLAN.md` in each folder answers four questions: what changed in the
   dataset for this method; what changes against the older implementation; why the plan is
   faithful; and whether it is the ideal method with only the dataset changed. It ends in a
   table of numbered decisions.
2. **Decide.** You picked a column for each decision. The choice became the default. The
   other option stays as a switch wherever it was built.
3. **Implement.** Three step scripts and a fourth for the full test set, each with explicit
   hyperparameters.
4. **Check.** `selftest.py` tests the data, the meeting and the method's arithmetic.
   `smoke_test.py` runs every step end to end on a few scenarios with a scripted model.
5. **Document.** `README.md` in each folder: commands, outputs, deviations, findings.

Every step of every baseline saves its conversations and its results.

```flow
data: 1100 CSA scenarios :: 720 train / 45 valid / 335 test
run: Step 1 :: collect or build the data
run: Step 2 :: label, explore or fit
run: Step 3 :: train or choose on valid
eval: Step 4 :: 335 test meetings, one run per table row
```

The content of steps 1–3 differs by baseline; step 4 is always the test set.

## 1.3 Status

> **No baseline has been run with Qwen3-8B yet. There are no results in this document.**
> Everything below describes code that passes its tests. The PyTorch code of every baseline has
> run on a small random model on a CPU, never on a GPU. Run each `smoke_test.py` on the GPU
> machine before a real run. Chapter 10 has the details.

## 1.4 Words used throughout

| word | meaning |
|---|---|
| **chair** | the decision-maker of a meeting. Speaks first and records the decision |
| **other participants** | the 4–6 non-chair agents ("advisors" in the code) |
| **private fact** | a fact only its owner can see until it is put on the record |
| **the record** | the facts that have been revealed, visible to everyone |
| **settlement** | the JSON decision the chair records at the end |
| **needed fact** | a fact some provenance check requires on the record |
| **decisive / supporting / distractor** | flips a content check / bears on the decision, no check asks for it / one of the dataset's `decoy_facts` |
| **pass rate** | share of a meeting's checks that pass. The training signal in most baselines |
| **control** | the plain meeting: same model, same prompts, no method |
| **chair-only row** | a row in which only the chair is changed; these rows are comparable with each other |
