"""STEP 4 of 4 - the full test set, one arm per run.

    python step4_evaluate.py --llm Qwen/Qwen3-8B --arm tom_belief --split test --who all --privacy repoint --coach_max_tokens 256 --belief_max_tokens 1024 --temperature 0.8 --top_p 0.95 --top_k 20 --seed 1

--arm none          the shared prompts, word for word (the control)
--arm basic         the paper's Basic prompt
--arm cot           CoT-Privacy
--arm tom_coach     ToM-Coach
--arm tom_belief    ToM-Belief  (default)
--arm self_focused  the Self-Focused ablation of ToM-Belief

--who all     (default) every participant is prompted with the arm, as in the paper
--who chair   only the chair is: the row comparable with PPDPP and EPO

--split test   (default) 335 meetings = 135 seen + 200 unseen
--split all    all 1100 scenarios
--split valid | test_seen | test_unseen | train

Give every run a --run_name (for example the arm's name); `python compare.py --runs none
basic cot tom_coach tom_belief` then compares the arms scenario by scenario.

Writes runs/step4_evaluate/<run_name>/:
    results.json         Pass Rate, Solved, Content, Prov., Turns - total, seen, unseen,
                         per domain, per number of participants; the information metrics;
                         how the arm behaved; problems; calls
    conversations.json   every meeting turn by turn, with what each participant was told
    chair_turns.json     every chair action next to the meeting's score, for quoting
    coach_notes.json     (tom_coach) every note
    belief_states.json   (tom_belief, self_focused) every state
    paper_table.txt      the row to paste into the table
    info_metrics.json
    by_domain.png  by_participants.png  coverage_by_turn.png  calls.png  arms.png
    info_metrics.png  + the coach or state plots of steps 2 and 3
    config.json  log.txt
"""
import arms
import config
import evaluate


def main():
    ap = config.parser(__doc__.split("\n\n")[0], split="test", coach=True, belief=True)
    g = ap.add_argument_group("step 4")
    g.add_argument("--arm", default="tom_belief", choices=list(arms.ARMS))
    args = config.parse(ap)
    evaluate.run_arms(config.STEP4, args, [args.arm], __doc__)


if __name__ == "__main__":
    main()
