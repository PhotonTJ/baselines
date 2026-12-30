# Sotopia-ToM on the new CSA dataset: plan

> Written for the previous version of the dataset (commit `448233552979`: train 675, test 380).
> The code now uses `data_new.zip` (train 720, valid 45, test 335). Dataset facts, counts and
> costs below are the old ones; the current ones are in `README.md`.
> A turn may now reveal one fact (`--max_reveals_per_turn 1`), as in the main environment.

> **Status: implemented.** Decisions S2, S4 and S7 were taken as the **alternative**
> column (every participant is prompted; the privacy sentences are repointed; one line is
> added to each mental-state table) and S11 as the default (one seed). The other eight
> rows were built as the default column; where the alternative was cheap it is a switch
> (`README.md`, section 12). With S2 the plan's "chair only" text below no longer describes
> the default: `--who chair` gives it. Scripted self-test (25 checks) and smoke test pass;
> no real model has been run yet. Where this plan and `README.md` differ, the README
> describes the code.

Sotopia-ToM: Yashwanth YS, Wang, Zeng, Zhou, Onoue, Varadarajan, Sap, arXiv 2605.02307
(v2, 08 Sep 2026). A benchmark plus a prompting study. **Nothing is trained.**

Sources read for this plan:

- the paper v2: method (5.3), setup, metric formulas, and the appendix, which prints every
  prompt (Figures 10–15), the judge prompts (18–21) and the Self-Focused ablation (23–24);
- code: the paper's link is the generic `sotopia-lab/sotopia`. It holds only a
  public/direct-message example (`examples/experimental/multi_agents_private_dm/`).
  **The coach and belief-state agent code is not released**; `sotopia-lab/sotopia-tom`
  does not exist. The dataset is on Hugging Face (`yashwanthys/sotopia-tom`);
- the old implementation, `CSA/baselines/sotopia_tom/`, and its 380-scenario results;
- this project's `eto/` folder, for the meeting rules this baseline must share.

Dataset: `anusa-saha/Coevolving_Social_Agents_Pipeline/new_dataset`, commit
`448233552979`, 1100 scenarios, same files and split as PPDPP, EPO and ETO.

## What Sotopia-ToM is, in one paragraph

Several agents, each holding private knowledge, a sharing policy ("MAY share" /
"MUST NOT share") and an objective that needs knowledge held by others, talk for up to 60
turns over public and direct messages. The paper compares four ways of prompting the
agents. **Basic**: pursue the objective. **CoT-Privacy**: five silent reasoning steps
before acting. **ToM-Coach**: before each turn a separate, stateless LLM call reads the
whole visible transcript and writes a 100–150 word note (intentions, beliefs about me,
beliefs about each other, privacy risk, recommendation), which is put in the agent's
context. **ToM-Belief**: a structured JSON belief state (per other agent: knows, does not
know, wants, thinks about me; plus sharing progress, memory, privacy risks) is initialised
before the conversation and updated each turn from the new messages only. Both ToM methods
also add the "ToM prompt" (five silent steps including a mental-state table). Every agent
uses the same model and the same method. Scores come from an LLM judge: disclosure
alignment (DA), inquiry alignment (IA), policy violations (CPV), efficiency (EFF) and
their geometric mean, InfoMgmt.

Here the method is given to the **chair**, as in PPDPP, EPO and ETO (S2).

## Proposed layout

`sotopia_tom/` is self-contained like `eto/`: its own copy of the data, split, meeting
rules, verifier and metrics, with a self-test that compares that copy with `common/` on
all 1100 scenarios when `common/` is present.

```
sotopia_tom/
  data/                 own copy of the 11 dataset files, manifest, split
  data.py verifier.py meeting.py metrics.py runlog.py llm.py mock_llm.py
  prompts.py            shared participant prompts + the paper's templates, adapted
  arms.py               basic, cot, tom_coach, tom_belief, self_focused: what each adds
  belief.py             the belief state: schema, initialise, update, repair, render
  info_metrics.py       judge-free DA / IA / EFF / InfoMgmt from the meeting record
  config.py  episode.py  evaluate.py
  step1_prompt_arms.py  STEP 1  none, basic, cot on valid
  step2_coach.py        STEP 2  ToM-Coach on valid
  step3_belief.py       STEP 3  ToM-Belief and Self-Focused on valid
  step4_evaluate.py     STEP 4  one arm on the full test set
  selftest.py  smoke_test.py  README.md  requirements.txt
```

No PyTorch training code: this is the first baseline that can be tested end to end on
this laptop with the scripted model.

---

## 1. Changes to the dataset (what matters for Sotopia-ToM)

Measured on all 1100 scenarios.

| | old dataset (old build) | new CSA dataset | consequence |
|---|---|---|---|
| participants | 3–5 | **5, 6 or 7** (364 / 368 / 368) | the mental-state table has 4–6 rows; coach note and belief state need more tokens (S9) |
| how a fact is disclosed | detected by word overlap (threshold 0.35) | **explicit**: the advisor replies `{"say", "reveal": [ids]}` and the environment puts the fact text on the record | "who knows what" is exact. DA / IA / EFF need neither a detector nor a judge |
| why an advisor reveals | free | each fact has a **trigger** ("You bring this up when …"), hidden from the chair | what the chair must infer is exactly what unlocks each advisor: a real theory-of-mind target |
| facts | few | about 12.8 per scenario: 5.1 decisive, 2.4 prerequisite, **5.3 distractors**; 5.7 must reach the record | the belief state must separate what matters from noise |
| when the chair acts | several times | **slot 0 and slot n only** (after every advisor has spoken once), then the settlement: 2 actions in 480 scenarios, 3 in 620 | see finding F3: at most two spoken turns, and the first is before anyone has spoken |
| chair's own facts | – | 2 or 3 per scenario, **none of them required** (0 of 1100) | the chair has nothing useful to share: its DA is empty, its job is inquiry |
| scoring | checks | deterministic verifier: content checks, provenance checks, acceptance conditions | no judge needed for the headline number |

## 2. Changes to the older implementation

| | old (`CSA/baselines/sotopia_tom/`) | planned |
|---|---|---|
| prompt templates | written from the paper's **prose** (v1 had no appendix prompts) | the paper's **own printed templates** (Figs 10–15), edited only where CSA has no such thing (S3) |
| arms | `stripped`, `basic`, `cot`, `tom_coach`, `tom_belief` | the paper's four, plus the shared plain chair as the control; `stripped` dropped (project invention); Self-Focused ablation optional (S1) |
| CoT | "CoT-Elicitation": printed a THINKING block, then TURN | silent, as in the paper: only the action is output (S6) |
| coach input | last 8 turns | the whole visible meeting, as in the paper |
| belief state | keys `agents / settled / open / ask_next`, no initialisation | the paper's schema (AgentBelief ×N, sharing_progress, memory ≤10, privacy_risks ≤5), initialised before the meeting, updated from new messages only |
| ToM prompt | absent: coach and belief output were pasted in alone | the Fig. 12 ToM prompt is added in both ToM arms, as in the paper |
| disclosure | word-overlap detector | the explicit `reveal` ids |
| metrics | `InfoMgmt3 = (DA·IA·EFF)^(1/3)` from detector rates | shared pass rate / solved / content / provenance as headline; judge-free DA, IA, EFF defined on the record (S10) |
| decoding | greedy, Qwen2.5-7B | the shared sampled settings, Qwen3-8B (S8) |
| dependencies | imported the old environment | self-contained folder |

## 3. Why this is faithful

- **Templates are the paper's.** Each arm's text is the printed figure with a fixed, listed
  set of edits: (a) the channel sentences (`to`, PUBLIC / PRIVATE, valid recipient names)
  are removed, because a CSA meeting has one public channel; (b) `leave` is removed,
  because the meeting's length is fixed and the chair ends it with the settlement;
  (c) "MAY share items" becomes "your private facts", "information you still need" becomes
  "what you still need on the record to decide"; (d) the JSON-action sentence becomes the
  shared reply format. `selftest.py` will diff each arm's text against the stored figure
  text and print exactly these edits, so the README can show them.
- **Mechanics are the paper's.** Coach: one stateless call per chair turn on the full
  visible meeting, 100–150 words, five sections. Belief: one initialisation call before
  the meeting, one update call per chair turn on the new messages only, the paper's four
  components and its caps (memory 10, risks 5).
- **Same model for coach / updater and agent**, as in the paper.
- **The chair sees only what the shared chair prompt shows.** Coach and updater get the
  same view: no triggers, motives, checks or other participants' unrevealed facts.
  `selftest.py` checks this on all 1100 scenarios.
- **The scaffold enters through the one slot every baseline uses** (`instruction` of the
  shared `chair_turn` / `chair_settle`), so the control arm is word for word the shared
  chair.

## 4. Is it ideal Sotopia-ToM, with only the dataset changed?

No, and the README must say so. What cannot carry over:

| paper | here | why |
|---|---|---|
| every agent uses the method | **chair only** (S2) | the advisors are the fixed environment of every baseline; changing them changes the task for all rows |
| public + direct messages | public only | CSA has no private channel. Step 3 "channel decision" has nothing to decide |
| MUST-NOT-share items, CPV | **none** (S4) | every fact is shareable; nothing can be violated. CPV is dropped, so InfoMgmt is a 3-term mean |
| 60 turns, agents may leave | 7–12 turns, chair speaks at most twice | fixed by the dataset |
| GPT-5.2 judge for DA / IA / EFF | read off the explicit `reveal` record (S10) | exact, free, and reproducible; a judge would add noise where the record is already exact |
| LLM agents with free-form replies | chair replies in one or two sentences | shared protocol |

Kept unchanged: the four strategies, their prompts, the coach's and the belief state's
structure, statelessness vs statefulness, one model for everything.

---

## Findings so far (before any code)

**About the paper**

- **F1. No agent code is released.** The plan is built from the printed prompts. Where the
  paper does not say how a note or state is placed in the agent's context, the choice is
  ours and is listed (S5).
- **F2. The paper's metrics are all judge-based and its headline (InfoMgmt) rewards
  withholding.** In CSA nothing should be withheld, so a third of the method's prompt text
  (leakage check, privacy risk, risk log) addresses a problem that does not exist here.

**About Sotopia-ToM on this task**

- **F3. The chair's first turn is before anyone has spoken** (slot 0 in all 1100
  scenarios). At that turn the coach has no transcript to analyse; only ToM-Belief has
  something (its initial state, built from roles and shared context). The second spoken
  turn comes after exactly one round. So the coach is called on real content **once or
  twice per meeting**, and the belief state gets **one or two updates**. The paper's own
  finding that exchange is front-loaded (plateau by round 4) softens this, but the
  stateful/stateless contrast is much weaker here than over 60 turns.
- **F4. The chair has nothing to share.** None of its 2–3 facts is required in any
  scenario. For the chair, DA is empty and "strategic sharing / reciprocity" has no
  object. The measurable quantity is **inquiry**: how many required facts the chair's
  questions bring onto the record.
- **F5. What must be inferred is the advisors' hidden triggers.** This is a cleaner
  theory-of-mind target than the paper's. It suggests the adapted mental-state table
  should ask "what would make each participant bring up what they hold" (S7).
- **F6. Token budget.** The shared chair turn is 96 tokens. A 100–150 word note for 4–6
  other participants and a JSON state with 4 lists per participant do not fit old limits
  (220). Planned: coach 256, belief 768, with truncated or unparseable JSON counted,
  reported and repaired by keeping the previous state.
- **F7. Qwen3-8B and "silent reasoning".** A small model told to reason silently may print
  the reasoning anyway. Whatever comes back is said in the meeting. The run must count
  chair turns that contain step headers or exceed two sentences, per arm.
- **F8. Cost is unequal across arms**, and must sit next to the table: none / basic / cot
  = 1 call per chair action; coach = 2; belief = 2 plus 1 initialisation.
- **F9. On the old data the arms were within noise** (All, 380 scenarios, Qwen3-8B:
  stripped 0.480, basic 0.477, CoT 0.459, coach 0.492, belief 0.506). Expect small gaps;
  S11 (seeds) decides whether they can be told apart.
- **F10. Advisors' reveals are sampled at 0.8**, so the same chair turn can succeed or
  fail by luck (ETO's finding F4). Arms should be compared on the same seeds, scenario by
  scenario (paired), not only by means.

---

## The four commands (as planned)

Run from inside `sotopia_tom/`. Every value shown would be the default. Nothing is trained;
steps 1–3 run on the 45 valid scenarios to check formats, token limits and parse rates,
step 4 is the test set.

**1. The single-call arms**

```bash
python step1_prompt_arms.py --llm Qwen/Qwen3-8B --arms none basic cot --split valid --temperature 0.8 --top_p 0.95 --top_k 20 --chair_max_tokens 96 --settle_max_tokens 768 --seed 1
```

- saves per arm `conversations.json`, `results.json`, `chair_turns.json`; and
  `arms_table.txt`, `arms.png`, `format_problems.json` (reasoning leaked into speech).

**2. ToM-Coach**

```bash
python step2_coach.py --llm Qwen/Qwen3-8B --coach_llm Qwen/Qwen3-8B --coach_max_tokens 256 --coach_temperature 0.8 --coach_at speak settle --split valid --seed 1
```

- saves `conversations.json` (each chair action with the coach's note beside it),
  `coach_notes.json`, `results.json`, `note_length.png`, `sections_present.png`.

**3. ToM-Belief and Self-Focused**

```bash
python step3_belief.py --llm Qwen/Qwen3-8B --state tom --belief_max_tokens 768 --belief_temperature 0.8 --memory_cap 10 --risk_cap 5 --update_at speak settle --split valid --seed 1
```

- `--state self_focused` is the paper's ablation (PlanningState instead of AgentBelief);
- saves `conversations.json`, `belief_states.json` (initial state and every update, per
  meeting), `results.json`, `state_size.png`, `json_valid.png`, `still_needed.png` (items
  the state calls "still needed" over the meeting).

**4. The full test set** (380 meetings = 180 seen + 200 unseen)

```bash
python step4_evaluate.py --llm Qwen/Qwen3-8B --arm tom_belief --split test --seed 1
```

- `--arm none | basic | cot | tom_coach | tom_belief | self_focused`; one run per row;
- saves `results.json`, `conversations.json`, `paper_table.txt`, `info_metrics.json`,
  `by_domain.png`, `by_participants.png`, and the arm's notes or states.

Every run folder also gets `config.json` and `log.txt`. Every meeting keeps each turn's raw
output, every extra call's prompt and output, the record, the settlement and each check's
result.

Cost for the test set: 380 meetings × (2–3 chair actions) × 1–2 calls, plus the advisors.
No GPU training. All arms: roughly six times the plain chair's test run.

---

## Decisions

| | decision | default (recommended) | alternative |
|---|---|---|---|
| **S1** | which arms | the paper's four (basic, CoT, ToM-Coach, ToM-Belief) + the shared plain chair as control | also the Self-Focused ablation (one more row; shows whether the gain is from theory of mind or from any state) |
| **S2** | who gets the method | the chair only, as in every other baseline | every participant, as in the paper (changes the advisors, so the row is not comparable with the others; about 4× the calls) |
| **S3** | prompt text | the paper's printed templates with the four listed edits | the old build's templates, to stay comparable with the old 380-scenario numbers |
| **S4** | privacy / leakage text (CoT step 4, ToM step 4, coach section 4, risk log) | **dropped**: nothing in CSA may not be shared | repointed: "do not state as fact anything that is not on the record" (keeps five steps; adds a rule the paper does not have) |
| **S5** | where the note / state enters | appended as the `instruction` of the shared chair prompt | a separate message before the shared prompt (shared prompt untouched, but two user messages) |
| **S6** | reasoning | silent, as in the paper | written out, then only the last line is spoken (old build; more tokens, not the paper's) |
| **S7** | mental-state table wording | the paper's: KNOW / WANT / THINK ABOUT ME | add one line: "what would make them bring up what they hold" (targets the hidden triggers, finding F5; a change to the paper's prompt) |
| **S8** | decoding | shared sampled settings for the chair, coach and updater | coach and updater greedy (less noise in notes; the paper does not state its temperatures) |
| **S9** | at the settlement | the scaffold is applied there too (the coach and the belief update run once more, on the full meeting) | spoken turns only; the settlement is the shared prompt |
| **S10** | information metrics | judge-free, from the record: IA = share of required facts revealed after a chair turn; EFF from the slot each required fact arrived; distractors revealed as the cost; InfoMgmt = (IA·EFF)^(1/2), DA and CPV reported as "not applicable" | an LLM judge with the paper's prompts (API cost, noise, and DA / CPV still have nothing to score) |
| **S11** | seeds | 1 seed, paired comparison scenario by scenario | 3 seeds per arm (3× cost; needed if gaps are as small as on the old data) |
| **S12** | steps 1–3 | by mechanism, on valid: single-call arms / coach / belief | by purpose: probe formats on 10 scenarios / all arms on valid / choose token limits on valid |

Shared settings, unchanged and still unconfirmed: the split, `Qwen/Qwen3-8B`, the turn
protocol, no limit on reveals per turn.

## Implementation order once approved

1. Copy the environment from `eto/` (without the training code), add the parity self-test.
2. `prompts.py`: the paper's figures stored verbatim, the adapted texts, the diff check.
3. `arms.py` and `belief.py` with the scripted model; self-tests that nothing hidden
   reaches the coach, the updater or the chair, and that a broken JSON state is repaired.
4. `info_metrics.py`, checked on hand-built meetings.
5. The four steps, the smoke test (runs fully on this laptop), the README.
