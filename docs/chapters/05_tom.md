# 5. Sotopia-ToM

Yashwanth YS et al., arXiv 2605.02307v2. Folder: `sotopia_tom/`. Run from inside it.

## 5.1 The method

A study of how to prompt agents that hold private knowledge and need each other's. **Nothing is
trained.** Each prompting strategy is an "arm".

| arm | what a participant gets before its turn | extra calls |
|---|---|---|
| `none` | nothing. **The control** | 0 |
| `basic` | pursue the objective, engage, answer questions | 0 |
| `cot` | silent steps: goal progress, information exchange, leakage check, action | 0 |
| `tom_coach` | a 100–150 word note from a **stateless** coach, then the theory-of-mind prompt | 1 per turn |
| `tom_belief` | its own JSON **belief state**, kept through the meeting, then the theory-of-mind prompt | 1 per participant at the start, then 1 per turn with new messages |
| `self_focused` | ablation: the same state, with a plan instead of beliefs about others | as `tom_belief` |

```flow
run: 1 Prompt arms :: none, basic, cot on valid
run: 2 Coach :: tom_coach on valid
run: 3 Belief :: tom_belief on valid
eval: 4 Test :: one run per arm, 335 meetings
```

Steps 1–3 play the 45 valid scenarios to check that the model follows each strategy. They select
nothing.

By default **every participant** gets the arm (`--who all`), as in the paper. `--who chair`
prompts only the chair and gives the row comparable with PPDPP, EPO and DAT.

## 5.2 How the prompts are built

1. `paper.py` stores the paper's eight printed prompts (Figures 10–15, 23, 24).
2. `tom_prompts.py` turns each into the text sent here through 40 named edits. Each edit must
   apply exactly once; the self-test checks that, and that no other word differs.
3. The result goes into the one instruction slot of the shared prompt. Removing it gives the
   shared prompt back, word for word.

**Why any edit is needed**

| tag | the paper has | a CSA meeting has | edit |
|---|---|---|---|
| channel | public and private messages | one public channel | removed |
| leave | agents may leave | a fixed length | removed |
| format | "only output the final JSON action" | the shared reply format | removed or reworded |
| terms | a labelled "may share" list | own private facts; for non-chairs, those whose trigger is met | reworded |
| privacy | "must not share" items | none, so the rule is **repointed**: the chair must not state as fact what is not on the record; others must not reveal a fact before its trigger is met | reworded |
| trigger | – | hidden conditions for revealing | one line added per mental-state table: *what would make them bring up what they still hold?* |
| map, schema | a knowledge map; structured output | neither | the roster; the JSON shape written into the prompt |

One sentence per role is also added, because CSA states no objective. Chair: *"to record a
decision that the facts on the record support"*. Others: *"to help the meeting reach a sound
decision"*.

## 5.3 Step 1 — the arms that only change the prompt

1. For each arm in `none basic cot`, play the 45 valid scenarios.
2. Each scenario starts from the same random state in every arm, so arms are paired by scenario.
3. Report scores, information metrics, and how often a participant spoke its silent reasoning
   aloud. Nothing is stripped: if it says its steps, that is what the meeting hears.

```bash
python step1_prompt_arms.py --llm Qwen/Qwen3-8B --arms none basic cot --split valid --who all --privacy repoint --temperature 0.8 --top_p 0.95 --top_k 20 --chair_max_tokens 96 --advisor_max_tokens 160 --settle_max_tokens 768 --seed 1
```

**Check:** `chair_turns_with_leaked_reasoning`, `other_turns_with_leaked_reasoning`,
`settlement_readable`.

## 5.4 Step 2 — ToM-Coach

Before each turn of each prompted participant:

1. Call the coach with everything that participant can see. It has no memory of earlier notes.
2. It writes five sections: intentions, beliefs about me, beliefs about each other, privacy risk,
   recommendation.
3. Insert the note and the theory-of-mind prompt into the participant's instruction slot.
4. Store the note, its length and which sections it has on that turn. Nobody else sees it.

```bash
python step2_coach.py --llm Qwen/Qwen3-8B --split valid --who all --privacy repoint --coach_max_tokens 256 --coach_temperature -1 --temperature 0.8 --top_p 0.95 --top_k 20 --seed 1
```

**Check:** `coach.mean_words`, `within_100_150_words`, `all_sections_present`, `note_length.png`.

## 5.5 Step 3 — ToM-Belief

**The state** (`belief.py`)

| part | content | limit |
|---|---|---|
| `beliefs` | one entry per other participant: knows, does not know, wants, thinks about me, brings up when | 6 items per list |
| `sharing_progress` | shared, not yet shared, acquired, still needed, progress towards the objective | 12 items per list |
| `memory` | what to remember | 10 (paper) |
| `privacy_risks` | risks seen so far | 5 (paper) |

1. **Before the meeting,** one call per prompted participant writes its initial state.
2. **Before each of its turns,** one call updates the state from the messages since its last
   update. No new messages, no call: this is the case for the chair's opening.
3. **Repair the reply.** Unknown names are dropped, a missing participant keeps its earlier
   beliefs, over-long lists are cut. A reply that is not readable keeps the previous state. Every
   repair is logged.
4. Render the state as text, add the theory-of-mind prompt, and play the turn.

```bash
python step3_belief.py --llm Qwen/Qwen3-8B --state tom --split valid --who all --privacy repoint --belief_max_tokens 1024 --belief_temperature -1 --list_cap 6 --temperature 0.8 --top_p 0.95 --top_k 20 --seed 1
```

**Check:** `state.update_not_json`. If it is above about 10%, raise `--belief_max_tokens`.

## 5.6 Step 4 — the test set

```bash
python step4_evaluate.py --llm Qwen/Qwen3-8B --arm tom_belief --split test --who all --privacy repoint --coach_max_tokens 256 --belief_max_tokens 1024 --temperature 0.8 --top_p 0.95 --top_k 20 --seed 1 --run_name tom_belief
```

1. Run once per arm: `none`, `basic`, `cot`, `tom_coach`, `tom_belief`.
2. Add chair-only rows with `--who chair --run_name <arm>_chair`.
3. Compare scenario by scenario, and measure the noise floor with a second seed of the control:

```bash
python compare.py --runs none basic cot tom_coach tom_belief --baseline none
python step4_evaluate.py --arm none --seed 2 --run_name none_seed2
python compare.py --by run --runs none none_seed2 --baseline none --name noise
```

**Every step saves** `conversations.json` (each turn with the note or state it was given),
`chair_turns.json`, `info_metrics.json`, `paper_table.txt`, score and coverage plots; steps 2 and 4
add `coach_notes.json`, steps 3 and 4 `belief_states.json`.

**Model calls on the test set**

| arm | `--who all` | `--who chair` |
|---|---|---|
| `none`, `basic`, `cot` | 3,120 | 3,120 |
| `tom_coach` | 6,240 | 4,078 |
| `tom_belief`, `self_focused` | 8,144 | 4,078 |

## 5.7 Information metrics

Read off the record, with no judge.

<div class="eq">
IA = needed facts on the record ÷ needed facts<br>
EFF = max(0, 1 − (median(t<sub>k</sub>) − 1) / (T − 1)), &nbsp; t<sub>k</sub> = turn fact k was revealed (T + 1 if never), T = turn cap<br>
InfoMgmt = √(IA · EFF) &nbsp; per meeting, then averaged
</div>

The paper's InfoMgmt is a four-term score from an LLM judge, so the two are not comparable.

## 5.8 Decisions

| | decision | used here | other option |
|---|---|---|---|
| S1 | arms | the paper's four and the control | `self_focused` is built too |
| S2 | who is prompted | **every participant** | `--who chair` |
| S3 | prompt text | the paper's printed prompts | – |
| S4 | privacy text | **repointed** | `--privacy drop` |
| S5 | where the note or state goes | the instruction slot | – |
| S6 | reasoning | silent | – |
| S7 | mental-state table | **one line added** | `--no_trigger_line` |
| S8 | coach and state decoding | sampled like the meeting | `--coach_temperature 0`, `--belief_temperature 0` |
| S9 | at the settlement | strategy applied | `--no_settle_scaffold` |
| S10 | information metrics | from the record | – |
| S11 | seeds | **1**, paired | `--seed` |
| S12 | steps 1–3 | by mechanism, on valid | – |

You named S2, S4, S7 and S11. The other eight are the plan's defaults and are still unconfirmed.

## 5.9 Is this Sotopia-ToM?

The strategies, the prompts and the state are the paper's. The environment is not: two things the
strategies manage, private channels and forbidden items, do not exist here. Its numbers are not
comparable with the paper's. No agent code is released; where the paper is silent (temperatures,
token limits, where a note is placed), the choice is this project's.

**Against the older implementation:** prompts from the paper's printed figures instead of its
prose; silent reasoning instead of a printed block; the coach reads the whole meeting instead of 8
turns; the paper's state schema with an initialisation; the theory-of-mind prompt in both
theory-of-mind arms.

## 5.10 What to expect

- **Prompting everyone changes the environment.** Expect more reveals, needed and distractor alike.
  `--who all` rows are not comparable with baselines that change only the chair.
- **Little room for a state.** The paper studies up to 60 turns; here the chair gets one or two
  state updates.
- **The repointed rule may raise provenance by itself.** `--privacy drop` separates that effect.
- **On the old dataset the arms were within noise** (0.459 to 0.506).
- **Not tested:** any real model. There is no training code, so the scripted tests reach the
  baseline's own code; they cannot show how Qwen3-8B follows the prompts.
