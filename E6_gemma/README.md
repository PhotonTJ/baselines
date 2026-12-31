# E6_gemma: E6 with Gemma 3 models

The same experiment as [E6](../E6/README.md): same data, prompts, meeting rules, rewards, LoRA sizes,
learning rates, schedule and seed. Only the models change, and what they force.

| | E6 | E6_gemma | Why |
|---|---|---|---|
| Router | Qwen3-4B | `google/gemma-3-4b-it` | as in ICLR's Gemma arm |
| Participants and DM | Qwen3-8B | `google/gemma-3-12b-it` | Gemma 3 has no 8B. **The model is 1.5x larger, so the two runs do not compare families at equal size** |
| `top_k` | 20 | 64 | each family's own recommendation |
| GPU memory | 90 GiB (96 GB card) | 77 GiB (80 GB card) | PARAM's A100 |

`NOTES.BRANCH_TEMP` = 1.6 and `SETTLE.TRAIN_TEMP` = 1.2 are the values E6 ran with. They were picked
on Qwen; the rehearsal stops the run if they do not suit Gemma.

Code that differs: `gemma.py` (loading the text model, end of reply, one `<bos>`, cache), its call
sites in `rl.py` and `opd.py`, one preflight test and one parser rule in `env.py` (a settlement
choice cut off inside a ```` ```json ```` fence still counts), and `param/`.

**Compare against this run's own untrained baseline first.** The Gemma-Qwen difference mixes model
family and size, and each side is one seed.

To run it: [param/RUN.md](param/RUN.md). Text-only checks: `python check.py`.
