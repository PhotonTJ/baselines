"""rehearsal_check.py - did the rehearsal (runs/E6_gemma_smoke) really exercise everything?
E6's gate, unchanged. Called by param/run.sh from the experiment folder."""
import csv, sys
from pathlib import Path
run = Path("runs/E6_gemma_smoke")
text = (run / "train/train.log").read_text(encoding="utf-8")
smoke = Path("param/smoke.log").read_text(encoding="utf-8", errors="replace")
steps = list(csv.DictReader(open(run / "train/train_steps.csv", encoding="utf-8")))
bad = []
if [s["phase"] for s in steps] != ["router", "agent", "dm", "dm"] * 2:
    bad.append("expected 8 steps, got {}".format([s["phase"] for s in steps]))
if not (run / "crash_test_done").exists() or "RESUMING" not in text:
    bad.append("the crash/resume test did not happen")
for word in ("[SKIP]", "[chunk error", "[update OOM]", "[env] OOM", "SKIPPED", "dropped (longer"):
    if word in smoke:
        bad.append("found {!r} in the log".format(word))
def told_apart(who, size):
    """Share of the GRPO groups whose samples did not all score the same."""
    x = [r for r in csv.DictReader(open(run / "train/train_rl_spans.csv", encoding="utf-8"))
         if r["who"] == who]
    g = [x[i:i + size] for i in range(0, len(x), size)]
    return sum(len({r["reward"] for r in q}) > 1 for q in g) / max(len(g), 1)
apart = {"notes": told_apart("notes", 4), "dm": told_apart("dm", 8)}
print("  groups with something to learn from: notes {notes:.0%}, settlements {dm:.0%}".format(**apart))
if apart["notes"] < 0.15 or apart["dm"] < 0.5:
    bad.append("the samples GRPO compares nearly all score the same")
spans = [r for r in csv.DictReader(open(run / "train/train_rl_spans.csv", encoding="utf-8"))
         if r["phase"] == "dm"]
if len(spans) < 0.95 * 2 * 8 * 4 * 8:       # 2 rounds x 8 scenarios x 4 saved meetings x 8
    bad.append("the DM trained on {} settlements, expected 512".format(len(spans)))
if len(list(csv.DictReader(open(run / "train/validation.csv", encoding="utf-8")))) != 7:
    bad.append("expected 7 validations")
# The notes must work before training: E5's froze and nothing showed it.
rows = list(csv.DictReader(open(run / "eval/baseline_scenarios.csv", encoding="utf-8")))
tot = lambda k: sum(float(r[k] or 0) for r in rows)
ups = max(tot("notes_updates"), 1)
turns = list(csv.DictReader(open(run / "eval/baseline_turns.csv", encoding="utf-8")))
changed = sum(float(r["notes_changed"] or 0) > 0 for r in turns)
print("  notes, untrained: {:.0f} updates, {:.0%} changed something, {:.0%} asked twice, {:.0%} "
      "failed; unreadable settlements {:.0f} of {}".format(
          ups, changed / ups, tot("notes_retried") / ups, tot("notes_failed") / ups,
          tot("settle_unreadable"), len(rows)))
if changed / ups < 0.25:
    bad.append("the notes hardly change after a reveal (read notes_raw in baseline_turns.csv)")
if tot("notes_failed") / ups > 0.2:
    bad.append("too many note updates in a broken format")
if not (run / "report/report.log").exists():
    bad.append("no report")
for s in steps:
    print("  step {gstep} {phase}: grad_norm {grad_norm}, settled {settled}, peak {peak_gib} GiB, "
          "{secs} s".format(**s))
print("REHEARSAL " + ("PASSED" if not bad else "FAILED: " + "; ".join(bad)))
sys.exit(bool(bad))
