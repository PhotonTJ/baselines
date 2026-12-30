# 3. PPDPP

*Plug-and-Play Policy Planner for LLM-Powered Dialogue Agents* (Deng et al., ICLR 2024,
arXiv 2311.00262). Folder: `ppdpp/`. Run from `new_baselines/`.

## 3.1 The method

A small classifier, the **planner**, picks a dialogue act at each free turn of the chair. A
frozen LLM turns the act into words. The planner is first trained on act-labelled turns, then by
reinforcement learning against an LLM critic that judges the outcome.

```flow
run: 1 Label :: 765 plain meetings; an LLM names the act of each chair turn
train: 2 Warm start :: cross-entropy, 10 epochs
train: 3 REINFORCE :: 1000 meetings, reward from the LLM critic
eval: 4 Test :: greedy act, 335 meetings
```

| part | here |
|---|---|
| planner | RoBERTa-large, linear head over 4 acts, dropout 0.5 |
| input | the meeting so far, newest turns kept, 512 tokens |
| chair, other participants, critic, annotator | Qwen3-8B, frozen |

**The act set** (`ppdpp/prompts.py`)

| act | what the chair is told |
|---|---|
| `ask` | Ask one named participant for information that has not come up yet and that bears on the decision. |
| `followup` | Press on something a participant has already said: get the exact detail it left vague, or question it. |
| `share` | Tell the group what has been put on the record so far, and ask how it changes the decision. |
| `decide` | handled by the environment: the chair records the settlement |

## 3.2 Step 1 — build the warm-start data

PPDPP needs dialogues whose turns carry a human strategy label. None exist for these meetings, so
they are made here.

1. Load the 720 train and 45 valid scenarios. Test scenarios are never touched.
2. Play each meeting once with the chair given **no act**.
3. For every chair turn, store the planner's view of the meeting just before it: the line "The
   group convenes to decide: …", then each turn as speaker and text, with revealed facts inline.
4. Label the turn. A settlement is `decide` by definition. Any other turn is labelled by the
   annotator prompt, which answers with one word.
5. Save the labelled turns. Count every reply that names no act.

```bash
python ppdpp/step1_make_sft_data.py --llm Qwen/Qwen3-8B --temperature 0.8 --top_p 0.95 --top_k 20 --seed 1
```

**Saves** `sft_data.json`, `conversations.json`, `results.json` (label counts, annotator failures,
the control chair's scores), `label_distribution.png`.

**Check:** the warning for any act with fewer than 20 training examples.

## 3.3 Step 2 — warm-start the planner

1. Encode each view as `"Speaker: text"` lines, cutting the oldest turns to fit 512 tokens.
2. Play 10 valid meetings with the untrained planner choosing acts greedily (the "before" probe).
3. Train with cross-entropy: AdamW, learning rate 6e-6, batch 8, 400 warm-up steps, weight decay
   0.01, gradient clipping 1.0, 10 epochs.
4. After each epoch, score the valid turns. Keep the epoch with the best macro-F1; ties go to
   the lower loss.
5. Play the same 10 meetings with the kept checkpoint (the "after" probe).

```bash
python ppdpp/step2_sft.py --llm Qwen/Qwen3-8B --planner roberta-large --epochs 10 --lr 6e-6 --batch_size 8 --warmup_steps 400 --weight_decay 0.01 --max_grad_norm 1.0 --max_seq_length 512 --dropout 0.5 --probe_meetings 10 --seed 1
```

**Saves** `planner/`, `predictions.json`, `conversations.json`, `results.json` (per-epoch metrics,
per-act precision and recall, confusion matrix), `loss.png`, `valid_metrics.png`,
`confusion_matrix.png`, `probes.png`.

**Check:** the warnings for an act that is never predicted, and for accuracy no better than always
answering the most frequent act.

## 3.4 Step 3 — reinforcement learning

Each episode is one meeting on a train scenario.

1. Start from the step 2 planner. Evaluate it greedily on the 45 valid scenarios (episode 0).
2. Take the next scenario from a shuffled pass over train.
3. At each free chair turn, **sample** an act from the planner. `decide` settles at once;
   otherwise the chair speaks with the act's instruction.
4. After each decision, compute the critic's reward (next table).
5. At the end, compute discounted returns, normalise them, and take **one** gradient step.
6. Every 100 episodes, play the 45 valid scenarios greedily and keep the checkpoint with the best
   critic reward. The earlier checkpoint wins a tie.

**The reward** (`prompts.py`, `episode.critic_reward`)

| situation | reward | judged by |
|---|---|---|
| no decision yet | −0.1 | the environment |
| meeting over, no decision recorded | −1.0 | the environment |
| "No, the decision ignores the information …" | −0.5 | LLM |
| "No, but the decision reflects some …" | +0.5 | LLM |
| "Yes, the decision reflects all …" | +1.0 | LLM |

The LLM is asked 10 times at temperature 1.1 and the readable verdicts are averaged. It is shown
the decisive and supporting facts. That is part of the answer key, and it stays with the critic.

<div class="eq">
R<sub>t</sub> = r<sub>t</sub> + γ R<sub>t+1</sub>, &nbsp; γ = 0.999<br>
G<sub>t</sub> = (R<sub>t</sub> − mean) / sd, &nbsp; over the last 500 returns <i>across</i> meetings<br>
loss = − Σ<sub>t</sub> log π(a<sub>t</sub> | s<sub>t</sub>) · G<sub>t</sub>
</div>

```bash
python ppdpp/step3_rl.py --llm Qwen/Qwen3-8B --planner roberta-large --episodes 1000 --lr 1e-6 --gamma 0.999 --critic_samples 10 --critic_temperature 1.1 --return_norm running --eval_every 100 --select_by critic_reward --seed 1
```

**Saves** `planner_best/`, `planner_last/`, `train_log.json` (one row per episode: acts,
probabilities, rewards, returns, loss), `conversations.json`, `valid_conversations.json`,
`loss.png`, `reward.png`, `pass_rate.png`, `acts.png`.

**Check:** the collapse warning (act entropy below 0.2 bits), and whether any RL checkpoint beat
episode 0. If none did, step 4 evaluates the warm-started planner and says so.

**Why returns are normalised across meetings.** The released code standardises inside each
meeting. With two decisions that always gives the same two numbers, whatever happened:

| rewards of the meeting | returns | inside the meeting (released code) | across meetings (here)* |
|---|---|---|---|
| −0.1, +1.0 (perfect) | 0.899, 1.0 | −0.707, +0.707 | positive, positive |
| −0.1, +0.75 | 0.649, 0.75 | −0.707, +0.707 | +0.37, +0.62 |
| −0.1, −0.5 (ignored the facts) | −0.600, −0.5 | −0.707, +0.707 | −2.77, −2.52 |

<p class="small">* With recent returns averaging 0.5, sd 0.40. Computed with
<code>planner.ReturnNormaliser</code>.</p>

## 3.5 Step 4 — the test set

1. Load the best planner. Acts are greedy, with dropout off.
2. Play the 335 test meetings. Each chair turn is still sampled by the LLM.
3. Score with the verifier and write the table row.

```bash
python ppdpp/step4_evaluate.py --llm Qwen/Qwen3-8B --planner roberta-large --policy rl --split test --seed 1
```

| row | `--policy` |
|---|---|
| **PPDPP** | `rl` |
| warm start only | `sft` |
| no planner (the control) | `none` |
| random acts | `random` |

## 3.6 Is this PPDPP?

The planner, its input, the warm start, REINFORCE, the sampled LLM critic and the greedy test
policy are the paper's, with its hyperparameters. The paper adapts three things per dataset, and
those are what changed here: the act set, the simulated users, and the critic's question.

**Deviations**

| | here | paper / released code | switch back |
|---|---|---|---|
| return normalisation | over the last 500 returns | inside each dialogue | `--return_norm episode` |
| reward before a decision | −0.1, the paper's own value for its bargaining task | depends on the task | – |
| dropout at test time | off | left on | – |
| act labels | an LLM annotator | humans | – |
| users | 4–6 simulated participants | one | – |

**Against the older implementation:** rebuilt from scratch. Dropped, because they are not PPDPP:
the verifier-reward arm with shaping, leak gating, the acceptance bonus, logit adjustment,
class-weighted loss. The text-matching disclosure detector is replaced by explicit reveals.

## 3.7 What to expect

- **There is little to plan.** With one or two decisions per meeting, expect PPDPP close to the
  control. Always report `none` and `sft` next to it.
- **`decide` has thin training data.** A chair given no act never settles early, so `decide`
  labels come only from forced settlements.
- **Cost:** 765 + 20 + 1,495 + 335 meetings, plus 10 critic samples per judged outcome.
- **Not tested:** the real RoBERTa planner. The planner code has run on a small random one.
- **Step 3 plays one meeting at a time:** the planner is updated after every meeting.
