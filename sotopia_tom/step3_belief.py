"""STEP 3 of 4 - ToM-Belief (and its Self-Focused ablation).

    python step3_belief.py --llm Qwen/Qwen3-8B --state tom --split valid --who all --privacy repoint --belief_max_tokens 1024 --belief_temperature -1 --list_cap 6 --temperature 0.8 --top_p 0.95 --top_k 20 --seed 1

Each participant keeps a JSON state. It is initialised before the meeting from what the
participant sees at the start (the paper's Figure 14) and updated before each of that
participant's turns from the messages since its last update only (Figure 15). The
participant is given the state and the ToM prompt (Figure 12).

--state tom           (default) the state models the others: per participant, what they
                      know, do not know, want, think about me (and, decision S7, what
                      would make them bring up what they hold).
--state self_focused  the paper's ablation (Figures 23-24): the same state with a planning
                      block (next actions, blockers, strategy) in place of the beliefs
                      about others. If it scores like ToM-Belief, the gain is from keeping
                      a state, not from modelling other people.

Run on the 45 valid scenarios, this step shows whether the model can keep the state at
all: how often a reply is not readable JSON (the previous state is then used), how the
state grows, and what it costs (one call per participant before the meeting and one per
turn).

Writes runs/step3_belief/<run_name>/:
    results.json           scores, information metrics, how the arm behaved (state calls
                           repaired / not JSON, state size, what the chair's state said of
                           its objective when it settled), problems, calls
    conversations.json     every meeting; each turn carries the state its speaker had
    belief_states.json     per meeting: every participant's initial state and every update,
                           with what had to be repaired and what they then said
    chair_turns.json       every chair action with its state, next to the meeting's score
    paper_table.txt  info_metrics.json
    state_size.png  state_repairs.png  coverage_by_turn.png  calls.png
    arms.png  info_metrics.png  by_domain.png  by_participants.png
    config.json  log.txt
"""
import config
import evaluate

ARM = {"tom": "tom_belief", "self_focused": "self_focused"}


def main():
    ap = config.parser(__doc__.split("\n\n")[0], split="valid", belief=True)
    g = ap.add_argument_group("step 3")
    g.add_argument("--state", default="tom", choices=sorted(ARM))
    args = config.parse(ap)
    evaluate.run_arms(config.STEP3, args, [ARM[args.state]], __doc__)


if __name__ == "__main__":
    main()
