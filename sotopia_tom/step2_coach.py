"""STEP 2 of 4 - ToM-Coach.

    python step2_coach.py --llm Qwen/Qwen3-8B --split valid --who all --privacy repoint --coach_max_tokens 256 --coach_temperature -1 --temperature 0.8 --top_p 0.95 --top_k 20 --seed 1

Before each turn of a participant, one STATELESS call reads everything that participant
can see and writes a note of 100-150 words: intentions, beliefs about me, beliefs about
each other, privacy risk, recommendation (the paper's Figure 13). The participant is then
given the note and the ToM prompt (Figure 12). The coach is the same model as the
participants, as in the paper.

Run on the 45 valid scenarios, this step shows whether the notes have the paper's shape
(length, the five sections) and what they cost: one extra call per turn.

Writes runs/step2_coach/<run_name>/:
    results.json           scores, information metrics, how the arm behaved (note length,
                           sections present, reasoning said aloud), problems, calls
    conversations.json     every meeting; each turn carries the note its speaker was given
    coach_notes.json       every note, who it was for, and what they then said
    chair_turns.json       every chair action with its note, next to the meeting's score
    paper_table.txt  info_metrics.json
    note_length.png  sections_present.png  coverage_by_turn.png  calls.png
    arms.png  info_metrics.png  by_domain.png  by_participants.png
    config.json  log.txt
"""
import config
import evaluate


def main():
    ap = config.parser(__doc__.split("\n\n")[0], split="valid", coach=True)
    args = config.parse(ap)
    evaluate.run_arms(config.STEP2, args, ["tom_coach"], __doc__)


if __name__ == "__main__":
    main()
