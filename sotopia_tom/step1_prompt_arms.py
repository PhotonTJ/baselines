"""STEP 1 of 4 - the arms that only change the prompt: none, Basic, CoT-Privacy.

    python step1_prompt_arms.py --llm Qwen/Qwen3-8B --arms none basic cot --split valid --who all --privacy repoint --temperature 0.8 --top_p 0.95 --top_k 20 --chair_max_tokens 96 --advisor_max_tokens 160 --settle_max_tokens 768 --seed 1

Nothing is trained in this baseline. Steps 1-3 run on the 45 valid scenarios to check, for
each strategy, that the model follows it: that it reasons silently instead of speaking its
steps, that the settlement stays readable, and (steps 2 and 3) that the coach's notes and
the belief states come out in the shape the paper describes. Step 4 is the test set.

    none    the shared prompts, word for word: the control every arm is compared with
    basic   the paper's Basic prompt (Figure 10)
    cot     CoT-Privacy (Figure 11)

Writes runs/step1_prompt_arms/<run_name>/:
    results.json           per arm: Pass Rate, Solved, Content, Prov., Turns (total, per
                           domain, per number of participants), the information metrics,
                           how the arm behaved, model-output problems, and each arm
                           against `none` scenario by scenario
    conversations.json     every meeting of every arm, turn by turn, with what each
                           participant was told
    chair_turns.json       every chair action next to the meeting's score, for quoting
    paper_table.txt        one row per arm, and the paired comparison
    info_metrics.json      IA, EFF, InfoMgmt, precision per arm
    arms.png  info_metrics.png  coverage_by_turn.png  calls.png
    by_domain_<arm>.png  by_participants_<arm>.png
    config.json  log.txt
"""
import arms
import config
import evaluate


def main():
    ap = config.parser(__doc__.split("\n\n")[0], split="valid")
    g = ap.add_argument_group("step 1")
    g.add_argument("--arms", nargs="+", default=["none", "basic", "cot"],
                   choices=["none", "basic", "cot"])
    args = config.parse(ap)
    evaluate.run_arms(config.STEP1, args, list(dict.fromkeys(args.arms)), __doc__)


if __name__ == "__main__":
    main()
