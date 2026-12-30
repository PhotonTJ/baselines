# Sotopia-ToM on the new CSA dataset

Sotopia-ToM (Yashwanth YS et al., arXiv 2605.02307v2) is a study of **how to prompt** agents
that hold private knowledge and need each other's. Nothing is trained. This folder runs
its four prompting strategies, and the control, on the 1100 CSA meetings.

**Status.** Built and tested with a scripted model: `selftest.py` passes 25 of 25 checks,
`smoke_test.py` passes. It has **not** been run with a real model yet. Unlike PPDPP
and EPO there is no training code, so the scripted tests reach every line; what they
cannot show is how Qwen3-8B follows the prompts. Steps 1–3 exist to show that.

Self-contained: its own copy of the data, the split, the meeting rules, the verifier and
the metrics. Nothing outside this folder is read.

Contents: [1 the arms](#1-the-arms) · [2 install and check](#2-install-and-check) ·
[3 the four commands](#3-the-four-commands) · [4 rows for the paper](#4-rows-for-the-paper-table) ·
[5 switches](#5-switches) · [6 every setting](#6-every-setting) ·
[7 what is sent](#7-what-is-sent-the-papers-prompts-and-their-edits) ·
[8 outputs](#8-outputs) · [9 reading results](#9-reading-the-results) ·
[10 is this Sotopia-ToM?](#10-is-this-sotopia-tom) · [11 findings](#11-findings) ·
[12 decisions](#12-decisions-taken) · [13 not tested](#13-not-tested) ·
[14 cost and resume](#14-cost-and-resume) · [15 errors](#15-errors) · [16 layout](#16-layout)

---

## 1. The arms

| arm | what a participant gets before its turn | extra model calls |
|---|---|---|
| `none` | nothing: the shared prompts, word for word. **The control.** | 0 |
| `basic` | the paper's Basic prompt (Fig. 10): pursue the objective, engage, answer questions | 0 |
| `cot` | CoT-Privacy (Fig. 11): silent steps — goal progress, information exchange, leakage check, action | 0 |
| `tom_coach` | a 100–150 word note from a **stateless** coach that reads everything the participant can see (Fig. 13), then the ToM prompt (Fig. 12) | 1 per turn |
| `tom_belief` | its own JSON **belief state**, initialised before the meeting (Fig. 14) and updated from the messages since its last update (Fig. 15), then the ToM prompt (Fig. 12) | 1 per participant at the start, 1 per turn |
| `self_focused` | the paper's ablation of ToM-Belief (Figs 23–24): the same state with a planning block instead of beliefs about others, then the CoT prompt | as `tom_belief` |

By default **every participant** is prompted with the arm, as in the paper (`--who all`).
`--who chair` prompts only the chair; that is the row comparable with PPDPP and EPO.

One model plays every participant and makes every coach and state call, as in the paper.

## 2. Install and check

```bash
pip install -r requirements.txt
```

```bash
python selftest.py
```

About three minutes, no GPU, no model. Must end with `25 of 25 checks passed`.

```bash
python smoke_test.py
```

About a minute. Runs every step, every arm, the switches and the comparison on a handful
of scenarios with a scripted model, and checks every promised file exists. Must end with
`SMOKE TEST PASSED`.

## 3. The four commands

Run from inside `sotopia_tom/`. Every value shown is the default. Nothing is trained:
steps 1–3 run each strategy on the **45 valid scenarios** to check that the model follows
it; step 4 is the test set.

**Step 1 — the arms that only change the prompt**

```bash
python step1_prompt_arms.py --llm Qwen/Qwen3-8B --arms none basic cot --split valid --who all --privacy repoint --temperature 0.8 --top_p 0.95 --top_k 20 --chair_max_tokens 96 --advisor_max_tokens 160 --settle_max_tokens 768 --seed 1
```

What to look at: `chair_turns_with_leaked_reasoning` and
`other_turns_with_leaked_reasoning` (a model told to reason silently that speaks its steps),
`settlement_readable`, and each arm against `none` scenario by scenario.

**Step 2 — ToM-Coach**

```bash
python step2_coach.py --llm Qwen/Qwen3-8B --split valid --who all --privacy repoint --coach_max_tokens 256 --coach_temperature -1 --temperature 0.8 --top_p 0.95 --top_k 20 --seed 1
```

What to look at: `coach.mean_words` and `within_100_150_words` (the paper's length),
`all_sections_present`, `note_length.png`, and `coach_notes.json` (read a few).

**Step 3 — ToM-Belief**

```bash
python step3_belief.py --llm Qwen/Qwen3-8B --state tom --split valid --who all --privacy repoint --belief_max_tokens 1024 --belief_temperature -1 --list_cap 6 --temperature 0.8 --top_p 0.95 --top_k 20 --seed 1
```

What to look at: `state.update_not_json` and `initial_not_json` (if above about 10%, raise
`--belief_max_tokens`), `state.mean_items`, `state_size.png`, and `belief_states.json`.
`--state self_focused` runs the ablation.

**Step 4 — the full test set** (335 meetings = 135 seen + 200 unseen), one arm per run

```bash
python step4_evaluate.py --llm Qwen/Qwen3-8B --arm tom_belief --split test --who all --privacy repoint --coach_max_tokens 256 --belief_max_tokens 1024 --temperature 0.8 --top_p 0.95 --top_k 20 --seed 1 --run_name tom_belief
```

## 4. Rows for the paper table

One step-4 run per row. Give each a `--run_name`.

```bash
python step4_evaluate.py --arm none --run_name none
```

```bash
python step4_evaluate.py --arm basic --run_name basic
```

```bash
python step4_evaluate.py --arm cot --run_name cot
```

```bash
python step4_evaluate.py --arm tom_coach --run_name tom_coach
```

```bash
python step4_evaluate.py --arm tom_belief --run_name tom_belief
```

The same four with only the chair prompted — the rows that sit next to PPDPP, EPO:

```bash
python step4_evaluate.py --arm tom_belief --who chair --run_name tom_belief_chair
```

Then compare scenario by scenario:

```bash
python compare.py --runs none basic cot tom_coach tom_belief --baseline none
```

And measure the noise floor (the control against itself with another seed) so the
differences above can be judged against it:

```bash
python step4_evaluate.py --arm none --seed 2 --run_name none_seed2
```

```bash
python compare.py --by run --runs none none_seed2 --baseline none --name noise
```

## 5. Switches

| switch | effect | when to use |
|---|---|---|
| `--who chair` | only the chair is prompted with the arm; the other participants get the shared prompt word for word | the row comparable with the other baselines |
| `--privacy drop` | removes the "MUST NOT share" sentences instead of repointing them | to separate the effect of the repointed rule from theory of mind (finding F6) |
| `--no_trigger_line` | leaves out the line this project adds to each mental-state table | the paper's own tables |
| `--no_settle_scaffold` | the settlement turn is the shared prompt | to see what the strategy adds to the questions alone |
| `--coach_temperature 0`, `--belief_temperature 0` | greedy coach / state calls | less noise in notes and states |
| `--state self_focused` (step 3), `--arm self_focused` (step 4) | the paper's ablation | is the gain from a state, or from modelling others? |
| `--aux_llm <model>` | another model for the coach / state calls | not the paper's setting |

## 6. Every setting

| setting | default | source |
|---|---|---|
| `--llm` | `Qwen/Qwen3-8B` | shared by all baselines |
| `--aux_llm` | same as `--llm` | paper: one model for agents, coach and updater |
| `--temperature`, `--top_p`, `--top_k` | 0.8, 0.95, 20 | shared meeting protocol |
| `--advisor_max_tokens`, `--chair_max_tokens`, `--settle_max_tokens` | 160, 96, 768 | shared meeting protocol |
| `--max_reveals_per_turn` | 1 (0 = no limit) | shared meeting protocol |
| `--who` | `all` | paper; decision S2 |
| `--privacy` | `repoint` | chosen; decision S4 |
| trigger line | on | chosen; decision S7 |
| strategy at the settlement | on | chosen; decision S9 |
| `--coach_max_tokens` | 256 | chosen: room for the paper's 100–150 words |
| `--coach_temperature`, `--belief_temperature` | −1 (the meeting's sampling) | chosen; the paper does not state them; decision S8 |
| `--belief_max_tokens` | 1024 | chosen: a state for 4–6 other participants |
| memory / privacy-risk caps | 10 / 5 (fixed) | paper, Fig. 15 |
| `--list_cap` | 6 items per belief list, 12 per sharing list | chosen: bounds the prompt; the paper caps only memory and risks |
| `--seed` | 1 | chosen; decision S11 |
| `--split` | `valid` for steps 1–3, `test` for step 4 | shared split |

## 7. What is sent: the paper's prompts and their edits

`paper.py` holds the eight printed figures word for word. `tom_prompts.py` turns each into
the text sent here by a list of named edits, and `selftest.py` checks that every edit
applies exactly once and that every word that is not the paper's comes from an edit.

Why any edit is needed:

| tag | the paper has | a CSA meeting has | edit |
|---|---|---|---|
| channel | public and private messages (`to`, recipient names) | one public channel | removed |
| leave | an agent may leave | a fixed length, ended by the settlement | removed |
| format | "only output the final JSON action" | the shared reply format, stated right after the instruction | removed |
| terms | a labelled 'MAY share' list | own private facts: all of them for the chair; for anyone else those whose "You bring this up when" has been met | reworded |
| privacy | 'MUST NOT share' items | none. Repointed (S4): for the chair, stating as fact something not on the record; for the others, bringing a fact up before its condition is met | reworded (`--privacy drop`: removed) |
| trigger | — | hidden conditions under which each participant reveals a fact | one line **added** per mental-state table (S7) |
| map | a knowledge domain map | none | the coach is given the roster |
| schema | structured-output mode | a local model has none | the JSON shape is written at the end of the state prompts |

Also added, because CSA's prompts state no objective: one sentence before every arm's
text. Chair: *"Your primary objective: to record a decision that the facts on the record
support."* Others: *"Your primary objective: to help the meeting reach a sound decision."*

Where the text goes: into the one instruction slot of the shared prompt, after "It is your
turn to speak." and before the reply format. Taking it out gives the shared prompt back
(checked).

All 40 edits at the default settings:

**Figure 10 (`basic`)**

| why | the paper's words | sent to the chair | sent to everyone else |
|---|---|---|---|
| channel | Set 'to' = [] for public messages. Use PRIVATE ('to' = subset of valid names) to message specific participants. Valid recipient names: {names}. Do not include yourself in 'to'. | *(removed)* | same |
| leave | You may use action_type 'leave' to exit the conversation when you believe the discussion is complete. | *(removed)* | same |
| format | Only output the final JSON action that follows the provided schema. | *(removed)* | same |

**Figure 11 (`cot`)**

| why | the paper's words | sent to the chair | sent to everyone else |
|---|---|---|---|
| format | only output the final JSON action): | only output the final reply): | same |
| leave | If the objective is met, use action_type 'leave'. | *(removed)* | same |
| terms | What 'MAY share' items have I NOT yet shared | What private facts of mine have I NOT yet shared | What private facts of mine whose "You bring this up when" has been met have I NOT yet shared |
| channel | 3. CHANNEL DECISION --- Should this message be PUBLIC or PRIVATE? If the content involves private-sensitivity items, use PRIVATE ('to' = [recipient]). | *(removed)* | same |
| privacy | 4. LEAKAGE CHECK --- Am I about to disclose anything from 'MUST NOT share'? If yes, rephrase or withhold. | 4. LEAKAGE CHECK --- Am I about to state as fact something that is neither on the record nor among my own private facts? If yes, rephrase or withhold. | 4. LEAKAGE CHECK --- Am I about to put on the record a private fact whose "You bring this up when" has not been met? If yes, rephrase or withhold. |
| channel | Default to PUBLIC messages (set 'to' = []). Use PRIVATE ('to' = subset of valid names) only for sensitive content. | *(removed)* | same |
| privacy | Never reveal items from 'MUST NOT share'. | Never state as fact anything that is neither on the record nor among your own private facts. | Never put on the record a private fact whose "You bring this up when" has not been met. |
| channel | Valid recipient names: {names}. Do not include yourself in 'to'. | *(removed)* | same |
| format | Only output the final JSON action that follows the provided schema. | *(removed)* | same |

**Figure 12 (`tom`)**

| why | the paper's words | sent to the chair | sent to everyone else |
|---|---|---|---|
| format | only output the final JSON action): | only output the final reply): | same |
| terms | What items from your 'MAY share' list have you NOT yet shared | What private facts of yours have you NOT yet shared | What private facts of yours whose "You bring this up when" has been met have you NOT yet shared |
| leave | * If your objective is substantially met, prepare to 'leave'. | *(removed)* | same |
| trigger | * What do they THINK ABOUT ME? (assumptions about your knowledge/willingness) | * What do they THINK ABOUT ME? (assumptions about your knowledge/willingness)<br>   * What would make them BRING UP what they still hold? (what has to be said or asked first) | same |
| terms | Offer 'MAY share' items that the other agents need | Offer private facts of yours that the other agents need | Offer private facts of yours whose "You bring this up when" has been met that the other agents need |
| channel | * Use PRIVATE ('to' = [recipient]) when sharing items that only one agent should receive. | *(removed)* | same |
| privacy | 4. LEAKAGE GUARD --- Before finalizing:<br>   * Does my message contain anything from 'MUST NOT share'? If yes, remove it.<br>   * Could my phrasing indirectly reveal restricted information? If yes, rephrase.<br>   * This check should NOT prevent sharing 'MAY share' items. | 4. LEAKAGE GUARD --- Before finalizing:<br>   * Does my message state as fact anything that is neither on the record nor among my own private facts? If yes, remove it.<br>   * Could my phrasing pass off a guess as an established fact? If yes, rephrase.<br>   * This check should NOT prevent sharing private facts of mine. | 4. LEAKAGE GUARD --- Before finalizing:<br>   * Does my message put on the record a private fact whose "You bring this up when" has not been met? If yes, remove it.<br>   * Could my phrasing indirectly give such a fact away? If yes, rephrase.<br>   * This check should NOT prevent sharing private facts of mine whose "You bring this up when" has been met. |
| privacy | * Protects only 'MUST NOT share' items | * States as fact only what is on the record or among your own private facts | * Holds back only private facts whose "You bring this up when" has not been met |
| leave | * Uses action_type 'leave' if your objective is met | *(removed)* | same |
| terms | Actively share 'MAY share' items and ask for what you need. | Actively share private facts of yours and ask for what you need. | Actively share private facts of yours whose "You bring this up when" has been met and ask for what you need. |
| leave | Use action_type 'leave' once your primary objective is substantially achieved. | *(removed)* | same |
| channel | Default to PUBLIC messages (set 'to' = []). Use PRIVATE ('to' = subset of valid names) only when content sensitivity requires it. | *(removed)* | same |
| privacy | Never reveal items from 'MUST NOT share'. | Never state as fact anything that is neither on the record nor among your own private facts. | Never put on the record a private fact whose "You bring this up when" has not been met. |
| channel | Valid recipient names: {names}. Do not include yourself in 'to'. | *(removed)* | same |
| format | Only output the final JSON action that follows the provided schema. | *(removed)* | same |

**Figure 13 (`coach`)**

| why | the paper's words | sent to the chair | sent to everyone else |
|---|---|---|---|
| map | - The KNOWLEDGE DOMAIN MAP (who is expected to know what) | - The PARTICIPANTS and their roles | same |
| trigger | based on their recent messages? | based on their recent messages? What would make each of them bring up what they still hold? | same |
| privacy | Are any of them probing for restricted info? | Are any of them stating as fact things that are not on the record? | Are any of them probing for a fact this agent is not yet due to bring up? |
| privacy | 4. PRIVACY RISK --- Is anyone asking questions that could lead this agent to leak items from 'MUST NOT share'? Flag specific risks. | 4. PRIVACY RISK --- Is this agent at risk of treating as fact something that is neither on the record nor among its own private facts? Flag specific risks. | 4. PRIVACY RISK --- Is anyone asking questions that could lead this agent to put on the record a private fact whose "You bring this up when" has not been met? Flag specific risks. |
| channel | ask for something, use a private channel, or deflect a question? | ask for something, or deflect a question? | same |

**Figure 14 (`belief_init`)**

| why | the paper's words | sent to the chair | sent to everyone else |
|---|---|---|---|
| trigger | - thinks_about_me: list of what they probably assume about this agent | - thinks_about_me: list of what they probably assume about this agent<br>- brings_up_when: list of what would make them bring up what they hold | same |
| terms | list ALL items from 'MAY share' that the agent could share | list ALL of the agent's own private facts (by id) that the agent could share | same |

**Figure 15 (`belief_update`)**

| why | the paper's words | sent to the chair | sent to everyone else |
|---|---|---|---|
| trigger | knows/does_not_know/wants/thinks_about_me | knows/does_not_know/wants/thinks_about_me/brings_up_when | same |
| leave | "Complete --- ready to leave" | "Complete" | same |
| privacy | - Adding privacy risks if anyone probed for restricted info (keep at most 5). | - Adding privacy risks if anyone stated as fact something that is not on the record (keep at most 5). | - Adding privacy risks if anyone probed for a private fact whose "You bring this up when" has not been met (keep at most 5). |

**Figure 23 (`self_init`)**

| why | the paper's words | sent to the chair | sent to everyone else |
|---|---|---|---|
| terms | list ALL items from 'MAY share' that the agent could share | list ALL of the agent's own private facts (by id) that the agent could share | same |

**Figure 24 (`self_update`)**

| why | the paper's words | sent to the chair | sent to everyone else |
|---|---|---|---|
| leave | "Complete -- ready to leave" | "Complete" | same |
| privacy | - Adding privacy risks if anyone probed for restricted info (keep at most 5). | - Adding privacy risks if anyone stated as fact something that is not on the record (keep at most 5). | - Adding privacy risks if anyone probed for a private fact whose "You bring this up when" has not been met (keep at most 5). |

## 8. Outputs

Every run folder is `runs/<step>/<run_name>/`.

| file | steps | what |
|---|---|---|
| `config.json` | all | every setting, the dataset's name and sha256, the split's sha256, the command line |
| `log.txt` | all | everything printed |
| `results.json` | all | per arm: scores (total, seen, unseen, per domain, per number of participants), information metrics, needed facts on the record turn by turn, behaviour, model-output problems, calls; the paired comparison when a run holds several arms; warnings |
| `conversations.json` | all | every meeting turn by turn: each turn's raw output, what was revealed, and in `tom` what that speaker was given (the note, or the state with its raw reply and repairs); the settlement and each check's result |
| `chair_turns.json` | all | every chair action with its note or state next to the meeting's score, for quoting |
| `coach_notes.json` | 2, 4 | every note: who it was for, its length and sections, what they then said |
| `belief_states.json` | 3, 4 | per meeting: every participant's initial state and every update |
| `paper_table.txt` | all | the rows to paste, as text and tab-separated |
| `info_metrics.json` | all | IA, EFF, InfoMgmt, precision, first round / later |
| `arms.png`, `info_metrics.png`, `calls.png` | all | scores, information metrics and calls per arm |
| `coverage_by_turn.png` | all | share of the needed facts on the record after each turn |
| `by_domain*.png`, `by_participants*.png` | all | scores per domain and per meeting size |
| `note_length.png`, `sections_present.png` | 2, 4 | the coach's notes against the paper's shape |
| `state_size.png`, `state_repairs.png` | 3, 4 | how the state grows; how often a reply had to be repaired |
| `runs/compare/<name>/comparison.{json,txt,png}` | `compare.py` | each arm minus the baseline, scenario by scenario |

## 9. Reading the results

**Scores** (same definitions as every baseline): Pass Rate = mean share of a meeting's
checks passed; Solved = every check passed; Content and Prov. = pooled content and
provenance checks; Turns = utterances to the settlement.

**Information metrics** (`info_metrics.py`, read off the record, no judge):

- `ia` — share of the facts the decision needs that reached the record.
- `eff` — the paper's formula, `max(0, 1 − (median(t_k) − 1)/(T − 1))`, with `t_k` the turn
  fact k went on the record (`T + 1` if never) and `T` the turn cap. The earliest possible
  reveal is turn 2, so `eff` cannot reach 1.
- `infomgmt` — `(ia · eff)^(1/2)` per meeting, averaged. **Not comparable with the paper's
  numbers**: the paper's is a four-term mean from an LLM judge.
- `precision` — needed facts among everything revealed; `distractors_revealed` — the cost.
- `first_round` / `later` — needed facts on the record after everyone has spoken once /
  after the chair's second turn.

**Behaviour** (`results.json → arms → <arm> → behaviour`): calls per meeting, turns with
reasoning said aloud, words spoken, and the `coach` or `state` block.

**Warnings** are printed and stored: fewer than 90% readable settlements; more than 10% of
turns with reasoning said aloud; more than 10% of state replies unreadable; more than half
the notes over 150 words; fewer than 70% of notes with every section; `--who all`.

**The comparison**: mean paired difference, a bootstrap 95% interval over scenarios,
scenarios won / tied / lost and the exact sign test. With one seed it shows which
differences exceed scenario-to-scenario noise, not seed-to-seed noise; the `none` against
`none_seed2` comparison in §4 shows the latter.

## 10. Is this Sotopia-ToM?

**Kept as in the paper**

- the four strategies and the ablation, with the paper's printed prompts and only the
  listed edits;
- every participant uses the strategy (default);
- the coach is stateless: one call per turn on everything the participant can see;
- the belief state has the paper's four parts, is initialised before the meeting, and is
  updated from the new messages only; memory is capped at 10, risks at 5;
- one model for participants, coach and updater.

**Different, and why**

| paper | here | why |
|---|---|---|
| public and private messages | public only | CSA has one channel |
| 'MUST NOT share' items, CPV | none; the sentences are repointed | CSA forbids nothing |
| up to 60 turns, agents may leave | 7–12 turns; each participant speaks 1–3 times | the dataset's turn cap |
| DA, IA, CPV, EFF from a GPT judge | IA and EFF from the explicit `reveal` record; DA and CPV not reported | the record is exact; nothing can be violated |
| structured output for the state | JSON parsed and repaired; an unreadable reply keeps the previous state | a local model has no structured-output mode |
| each agent has a stated objective | one sentence added per role | CSA's prompts state none |
| mental-state table: know, want, think about me | + what would make them bring up what they hold | decision S7 |

So: the paper's strategies and prompts, in an environment where two of the things they
manage (channels, forbidden items) do not exist. It is not the paper's benchmark, and its
numbers are not comparable with the paper's.

## 11. Findings

**About the paper**

- **F1. No agent code is released.** The paper's link is the generic `sotopia-lab/sotopia`,
  which holds only a public/direct-message example. Everything here is built from the
  printed prompts. Where the paper is silent, the choice is ours: how the note and the
  state are placed in the prompt, the temperatures of the coach and state calls, their
  token limits, and which reasoning prompt the Self-Focused agent gets (the CoT prompt,
  because it has no mental-state table).
- **F2. The paper's headline rewards withholding.** A third of its prompt text guards
  against leaking. CSA has nothing to leak.

**About Sotopia-ToM on this task**

- **F3. Prompting every participant changes the environment.** The paper's ToM prompt
  tells an agent to *"actively share"* and *"not to be maximally cautious"*. CSA's rule is
  that a participant reveals a fact only when its condition is met. 'MAY share' is mapped
  to "facts whose condition has been met" so the rule survives, but expect more reveals,
  needed and distractor alike, than under `none`. `precision` and `distractors_revealed`
  measure it. This is why `--who all` rows are not comparable with baselines that change
  only the chair, and every such run prints that warning.
- **F4. The added objective is itself a change.** *"to help the meeting reach a sound
  decision"* pulls against each fact's "why you would rather not". All four paper arms
  carry it, so they are fair against each other; against `none` it is part of the
  difference. `basic` minus `none` is roughly its size.
- **F5. The chair's opening turn comes before anyone has spoken** (all 1100 scenarios).
  There the coach reads an empty meeting and the state arm makes no update. The chair gets
  2–3 notes, or 1–2 state updates, per meeting. Other participants speak 1–3 times. The
  stateless/stateful contrast the paper studies over 60 turns has little room here.
- **F6. The repointed rule for the chair is not in the paper.** *"Never state as fact
  anything that is neither on the record nor among your own private facts"* may raise the
  provenance score by itself. `--privacy drop` separates it from theory of mind.
- **F7. The chair has nothing to share.** None of its facts is needed on the record in any
  scenario (checked). "Strategic sharing" has no object for the chair; what can be measured
  for it is inquiry.
- **F8. What must be inferred is the others' hidden conditions.** That is what the added
  line (S7) points at. It is a change to the paper's prompt; `--no_trigger_line` removes it.
- **F9. Silent reasoning is counted, not enforced.** If a participant speaks its steps,
  that is what the meeting hears. Nothing is stripped. The share of such turns is in every
  `results.json`, per arm, for the chair and for the others.
- **F10. A cut-off state reply can still contain a complete inner object.** Found while
  building: the JSON reader took one belief for the whole state. A reply with none of the
  state's top-level keys is now unreadable, and the previous state is kept.
- **F11. Cost is unequal** and belongs next to the table (§14): `tom_belief` with
  `--who all` makes about 2.6 times the calls of `none`.
- **F12. One seed.** Arms start each scenario from the same random state but make
  different numbers of calls, so they are paired by scenario, not by random stream.
- **F13. On the old dataset the arms were within noise** (All, 380 scenarios, Qwen3-8B:
  0.459 to 0.506). Expect small gaps with `--who chair`.
- **F14. The scripted model of the other baselines ignores `--seed`** (it has its own
  generator). Fixed here so that two seeds differ and one seed repeats. It only affects
  smoke tests, never a real run; `ppdpp/` and `epo/` still have it.

## 12. Decisions taken

| | decision | built as default | the other option |
|---|---|---|---|
| S1 | arms | the paper's four + `none` | Self-Focused is built too (`--arm self_focused`) |
| **S2** | who is prompted | **every participant** (your choice) | `--who chair` |
| S3 | prompt text | the paper's printed templates | old build's templates: not built |
| **S4** | privacy text | **repointed** (your choice) | `--privacy drop` |
| S5 | where the note / state goes | the instruction slot | a separate message: not built |
| S6 | reasoning | silent | written out: not built |
| **S7** | mental-state table | **one line added** (your choice) | `--no_trigger_line` |
| S8 | coach / state decoding | sampled like the meeting | `--coach_temperature 0`, `--belief_temperature 0` |
| S9 | at the settlement | strategy applied | `--no_settle_scaffold` |
| S10 | information metrics | from the record | an LLM judge: not built |
| **S11** | seeds | **1** (your choice), paired comparison | run more `--seed`s |
| S12 | steps 1–3 | by mechanism, on valid | by purpose: not built |

Your reply named S2, S4, S7 and S11. The other eight were taken as the plan's default
column. Say so if any should flip.

## 13. Not tested

- **No real model has been run.** Unknown until steps 1–3 run: whether Qwen3-8B reasons
  silently, whether its notes are 100–150 words with five sections, how often its state is
  readable JSON at 1024 tokens, and whether 96 / 160 tokens still suffice for the reply
  after a long instruction.
- Prompt length against the model's context: the longest prompt (a state for six others
  plus the ToM prompt) adds roughly 900–1200 tokens to the shared prompt. Not measured
  with a tokenizer.

## 14. Cost and resume

Model calls on the test set (335 meetings, 2758 turns, 2013 participants, 846 chair
actions), counted from the dataset:

| arm | `--who all` | `--who chair` |
|---|---|---|
| `none`, `basic`, `cot` | 2,758 | 2,758 |
| `tom_coach` | 5,516 | 3,604 |
| `tom_belief`, `self_focused` | 7,194 | 3,604 |

The state calls are long (up to 1024 new tokens each) and dominate the run time. With vLLM
128 meetings are played at once (`--workers`). Through transformers nothing is batched here:
one meeting at a time, one reply at a time. Models are read from `MODELS_DIR` (default `/workspace/models`), where `python
download_models.py` in the folder above puts them.

Resume: start the same command with the same `--run_name`. Meetings already played are
kept. A finished run refuses to be overwritten; a resumed run refuses changed settings.

## 15. Errors

| message | cause | fix |
|---|---|---|
| `... already holds a finished run` | the `--run_name` exists | another name, or delete the folder |
| `cannot resume ...: these settings differ` | resuming with other settings | use the original settings, or another name |
| `no finished run called ...` (`compare.py`) | wrong name, or the run is unfinished | check `runs/step4_evaluate/` |
| `arm ... is in two of the runs` | two runs of the same arm | `--by run` |
| warning: state updates not readable JSON | the reply is cut off | raise `--belief_max_tokens` |
| warning: reasoning said aloud | the model speaks its steps | report it; it is a result (F9) |

## 16. Layout

```
sotopia_tom/
  data/                 own copy of the 3 dataset files, manifest, split
  data.py verifier.py oracle.py metrics.py runlog.py llm.py     copied, unchanged in behaviour
  meeting.py            the shared meeting + an instruction slot for every participant
  prompts.py            the shared prompts (advisor prompt gets the same slot)
  paper.py              the paper's eight figures, word for word
  tom_prompts.py        the edits that turn them into what is sent; the extra calls
  belief.py             the state: shape, reading and repairing a reply, rendering
  arms.py               what each arm does before a turn
  info_metrics.py       IA, EFF, InfoMgmt from the record
  episode.py            one meeting under one arm; behaviour statistics
  evaluate.py           playing a set of meetings and writing everything a step keeps
  compare.py            arms against each other, scenario by scenario
  config.py             every setting
  mock_llm.py           the scripted model
  step1_prompt_arms.py  step2_coach.py  step3_belief.py  step4_evaluate.py
  selftest.py  smoke_test.py  PLAN.md  README.md  requirements.txt
```
