# PPDPP on the new CSA dataset: plan

> Written for the previous version of the dataset (commit `448233552979`: train 675, test 380).
> The code now uses `data_new.zip` (train 720, valid 45, test 335). Dataset facts, counts and
> costs below are the old ones; the current ones are in `README.md`.
> A turn may now reveal one fact (`--max_reveals_per_turn 1`), as in the main environment.

> **Status: implemented.** This is the plan as written before the code. Three things
> changed during the build (explicit reveals instead of a text-matching detector, a
> seen/unseen split instead of 70/10/20, and the reward for a turn with no decision yet).
> `README.md` in this folder says what changed and why, and is the current description.

Dataset: `anusa-saha/Coevolving_Social_Agents_Pipeline/new_dataset`, pinned to commit
`448233552979` ("Full new dataset done", 2026-12-07). The dataset has 11 files × 100
scenarios, so 1100 in total.

Old implementation reviewed: `CSA/baselines/ppdpp` (vendored upstream PPDPP, modified in
place) plus `CSA/baselines/csa_core` (split, detector, verifier).

## Proposed layout

```
new_baselines/
  common/          written once, imported by every baseline (the measuring instrument)
    data.py        fetch the pinned files, load them, give each scenario a uid, build the split
    verifier.py    evaluate content_checks / provenance_checks against a settlement
    detector.py    lexical disclosure detector (did an advisor's utterance reveal fact X)
    metrics.py     Pass Rate, Solved, Content, Prov., Turns (same definitions as the paper table)
    selftest.py    split is disjoint, verifier reproduces gold, no prompt leaks a hidden fact
  data/raw/        the 11 JSON files at the pinned commit (+ sha256 manifest)
  ppdpp/           this plan
  eto/ ...         later
```

Everything is written from scratch. Nothing is imported from the old `baselines/` tree.

---

## 1. Changes to the dataset

All numbers below were measured over all 1100 scenarios of each version.

| | old dataset | new dataset |
|---|---|---|
| participants per meeting | 3–5 | **5–7** |
| private facts per scenario | 3 (2–4) | **12.8 (10–15)**, ~2 per agent |
| facts owned by the chair | never | **2–3 in every scenario** (1,960 of them decisive) |
| kinds of fact | all decisive | **decisive** 5.1, **prerequisite** 2.4 (must be revealed for provenance, never decisive), **distractor** 5.3 (crediting one fails a check) |
| fact fields | owner, text | owner, text, **trigger** (what question makes the holder share it), **motive** (why they are reluctant) |
| agent fields | id, name, role | + **personality** paragraph, **big_five** scores |
| provenance checks | 1.3, simple | **6.1**, chained ("PF3, PF7, PF4 revealed **and** PF4 in justification") + one "no distractor credited" check |
| content checks | 6.9 | 7.1 (same style: substring tests on decisions/commitments) |
| turn order | chair usually first | chair **always** first |
| turn_cap | 10–20 utterances | 7–12 utterances = n_agents + 1…5 |
| chair turns inside the cap | mostly 4 | **exactly 2 in all 1100** |
| settlement schema | messy (2 nested, `revealed` in only 281) | clean: decisions, credited_facts, commitments, justification_fact_ids, revealed in all 1100 |
| scenario_id | `scenario_1` (repeats across domains) | `healthcare_1` (globally unique) |
| domain names | `family_friends_informal`, `workplace_interpersonal` | `friends_family_informal`, `workspace_interpersonal` |

What this means for any baseline:

- The chair now has its own facts. These include decisive facts, so the chair's view must
  include them.
- Most facts are traps or prerequisites. "Draw out everything" is no longer the right goal.
- Advisors are written to **withhold** facts until the matching trigger question is asked.
  The trigger and motive fields only make sense if the advisor simulator sees them.
- Under the dataset's own turn order and cap, the chair speaks twice: once to open and once
  more. That is a hard limit for a planner that acts once per chair turn (see decision D1).

---

## 2. Changes to the old PPDPP implementation

### Keep (this is the method)

| PPDPP component | value kept |
|---|---|
| planner | RoBERTa-large + linear head over a fixed dialogue-act set |
| stage 1 | supervised warm start on act-labelled chair turns (cross-entropy) |
| stage 2 | REINFORCE, γ = 0.999, lr = 1e-6, returns whitened per episode; one action sampled per chair turn |
| planner input | dialogue history right-truncated to 512 tokens, `"Speaker: text"` per turn |
| reward | LLM critic: 10 samples at temperature 1.1, each verbal verdict mapped onto a 4-step ladder {-1, -0.5, 0.5, 1}, then averaged |
| termination | critic reward = 1 (the CIMA rule the old port used), or the turn budget is reached |
| user side | LLM simulator, frozen, role-played from the scenario |
| test time | greedy act (argmax) |

### Must change (forced by the new dataset)

1. **The chair owns facts.** The old loader rejected these scenarios ("owned by the
   chair"). In the new version, the chair prompt renders the chair's own facts as private
   facts.
2. **Advisor simulator prompt.**
   - Add each advisor's personality paragraph.
   - Add each fact with its trigger and motive, and the instruction: "share a fact when
     someone asks what its trigger describes".
   - Remove the old "share it when it bears on the decision" line. It contradicts the
     withholding design.
3. **Disclosure detection.**
   - Only advisors' facts can become "revealed". The chair's own facts are never required
     to be revealed, in any provenance check.
   - The 0.35 word-overlap threshold has to be **re-calibrated** on the new facts, which
     are longer. The plan is to hand-label ~200 advisor turns and pick the threshold by F1.
     If the threshold is not changed, it is still re-checked.
4. **Critic prompt.** The old critic asked whether the settlement reflects "all the
   information the advisors held" and listed every fact. With distractors, that rewards
   crediting traps. The new critic lists only the facts that bear on the decision
   (decisive + prerequisite) and asks the same 4-step question. See decision D2.
5. **Settlement turn.**
   - The schema now always includes `revealed`.
   - Settlements have about 7 decisions plus 3 commitments, so the settlement budget goes
     from 512 to 768 tokens.
   - JSON from the chair's settling turn is parsed directly. The fallback extractor is
     kept, used only when no JSON was produced, and its use is counted.
6. **Split.** Rebuilt for the new 1100: stratified on (domain, num_agents), fixed seed,
   70/10/20. See decision D3.
7. **The SFT corpus must be rebuilt.** The old annotated turns come from old scenarios.
   Steps:
   1. Roll out the frozen dialogue model on the **train split only**.
   2. Label each chair turn with one of the acts, using the same annotator and prompt.
   3. Audit the labels.
   4. Fine-tune.

   No old checkpoint is reused.
8. **Turn protocol.** This follows decision D1.

### Drop (old-port additions that are not PPDPP)

- The `verifier` reward arm with potential-based shaping and the -0.1 step penalty. It
  could come back as a clearly labelled ablation, but it would not be "PPDPP". See D5.
- Leak-invalidation gating, the acceptance-condition LLM bonus, logit adjustment and
  class-weighted cross-entropy.
- The diagnostic scripts, and the ESConv / CIMA / CraigslistBargain code paths.

### The act set: keep the old four

`ask` (ask one named participant), `followup` (press an answer already given), `share`
(relay a disclosure, ask its effect) and `decide` (emit the settlement JSON).

These still cover the new task, so keeping them makes old and new PPDPP comparable.
Triggers make *whom* and *what* to ask matter more. In PPDPP that content belongs to the
LLM that renders the act, not to the planner.

---

## 3. Why this is faithful

PPDPP (Deng et al., 2024) defines the method as five pieces:

1. a small plug-in policy over a dataset's dialogue-act set;
2. SFT on act-annotated dialogues;
3. RL by self-play against an LLM user simulator;
4. reward from an LLM critic whose verbal verdict maps onto an ordinal scale;
5. a frozen LLM that turns the chosen act into an utterance.

All five are kept unchanged in structure and hyperparameters.

The paper itself changes exactly three things between its datasets (ESConv, CIMA,
CraigslistBargain):

- the **act set**;
- the **user-simulator persona** (ESConv: emotion + problem; CB: the seller's price and
  item);
- the **critic question and its 4-step ladder** (ESConv: worse / same / better / solved;
  CIMA: incorrect / did not try / part / whole).

Those are the only places this plan changes anything:

- the persona now carries what the new data defines (personality, facts, trigger, motive);
- the critic asks about the new goal (settle on the facts that matter, not on traps).

A critic that knows the answer has precedent in the paper. CIMA's critic is given the
target translation. So a critic that knows which facts are decisive is within the method's
own design, and it never reaches the chair or the advisors.

The reward and the measurement are kept apart.

- **Reward:** PPDPP's critic, used for training.
- **Reported score:** `common/verifier.py` on the dataset's executable checks. It is the
  same code that scores every other baseline and our method. A gain therefore cannot come
  from a scorer the method itself trained against.

---

## 4. Is it ideal PPDPP, with only the dataset changed?

| component | PPDPP paper | old port | new plan |
|---|---|---|---|
| planner | RoBERTa-large classifier | same | same |
| warm start | SFT on human-annotated acts | SFT on LLM-annotated acts | SFT on LLM-annotated acts (no human corpus exists) |
| RL | REINFORCE, γ 0.999, lr 1e-6 | same | same |
| reward | LLM critic, 10 × T 1.1, ladder | critic (default) + verifier arm | **critic only** |
| episode end | critic says solved / max turns | same, CIMA rule | same |
| user | 1 LLM user | n advisors, dataset order | n advisors with personality, triggers and motives |
| backbone | Vicuna-13B / ChatGPT | Qwen2.5-7B-Instruct | D4 |
| extras | none | shaping, leak gate, acceptance bonus, logit adjust, class weights | **none** |

**Deviations that remain**, all forced by the setting rather than chosen:

- **Multi-party.** The planner acts once per chair turn, and the advisors speak in the
  dataset's order as part of the environment. Upstream PPDPP is two-party.
- **Annotated acts.** These come from an LLM annotator, not from humans.
- **Backbone.** The backbone is whichever one all baselines share (D4), not Vicuna.

Everything else is upstream PPDPP.

---

## Decisions needed before implementing

**D1. Turn protocol (the most important decision).** The baselines and our method must
use the same protocol, or the table compares protocols rather than methods.

- **(a) The dataset's own order and cap.** The chair speaks first and gets 2 turns. The
  planner makes 2 decisions, and the second one has to settle.
- **(b) The protocol our method uses on the new data.**
  - Today that is round-robin with the decision-maker last and T_MAX = 4.
  - With 5–7 agents, the chair would **never** speak, so T_MAX must change for the new
    data anyway.
- **(c) The dataset's order, but with no cap on chair turns.** The chair gets a final
  settling turn after the cap.

Recommendation: decide this for **all** methods at once, then apply it here.

**D2. Critic fact list.** Recommended: decisive + prerequisite advisor facts. The
alternative is decisive facts only.

**D3. Split.** Recommended: all 1100, giving about 770 / 110 / 220 for train / valid /
test. The alternative is 50 per domain (550), as in the old repo.

**D4. Backbone** (dialogue model, advisor simulator and critic). The old port used
Qwen2.5-7B-Instruct, and our main runs use Qwen3-8B. It should be the same for every
baseline.

**D5. Verifier-reward ablation.** Drop it (recommended), or keep it as a separately named
row.

## Implementation order once D1–D5 are settled

1. `common/`: fetch the pinned data, then write the loader, split, verifier and detector.
   Selftest: the verifier gives 100% on a gold settlement built from each scenario's
   acceptance conditions.
2. `ppdpp/env.py`: the meeting, the turn protocol, the chair/advisor/critic prompts and
   disclosure tracking.
3. `ppdpp/rollout.py` → `annotate.py` → `sft.py`: the warm start, on the train split only.
4. `ppdpp/rl.py`: REINFORCE against the critic, with checkpoints on valid.
5. `ppdpp/evaluate.py`: test split, greedy. Writes episodes JSONL, turns CSV and the
   paper-table metrics.
6. Smoke test with a scripted LLM (CPU, no GPU) before any real run.
