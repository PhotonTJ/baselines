# Running E6_gemma on PARAM Rudra (one A100 80 GB)

Before you start, accept the Gemma licence on both model cards with the account of your token:
[gemma-3-4b-it](https://huggingface.co/google/gemma-3-4b-it),
[gemma-3-12b-it](https://huggingface.co/google/gemma-3-12b-it).

```bash
# 1. from the PC
scp -P 4422 -r C:\Users\ARYAN\Documents\Research\Ellicit\ACL\Experiments\E6_gemma aryanv_iitp@paramrudra.iitp.ac.in:~/EXP/

# 2. on login04: setup, once (~33 GB download)
tmux new -A -s e6g
sed -i 's/\r$//' ~/EXP/E6_gemma/param/*.sh
export HF_TOKEN=...
bash ~/EXP/E6_gemma/param/setup.sh 2>&1 | tee ~/EXP/E6_gemma/param/setup.log

# 3. on login04, in the same tmux: the run, inside your GPU hold
squeue --me
JOBID=<hold id> bash ~/EXP/E6_gemma/param/run.sh      # Ctrl+b, then d, to leave it running
```

`run.sh` runs a GPU check, then a rehearsal on 32 scenarios with one deliberate crash, then the real
run. The real run starts only if the first two pass.

- **Time:** not measured. E6 took ~63 h with an 8B model; the 12B should add 20-50%, so expect 75-95 h.
  That is longer than a 45 h hold: take a longer one, or resume.
- **The hold ended, or it crashed:** run the step 3 command again with the new job id. It resumes from
  the last optimiser step. Never overwrite `runs/` when you re-upload.
- **Watch:** `tail -f ~/EXP/E6_gemma/param/run.log`;
  `grep VALIDATION ~/EXP/E6_gemma/runs/E6_gemma/train/train.log`
- **Memory:** PyTorch is capped at 77 GiB, so nvidia-smi should stay under 78 GiB. The whole card must be free.
- **At the end** the results and the adapters are packed as two `.tar.gz` files in `~/EXP/E6_gemma/`.

If the rehearsal fails with "the samples GRPO compares nearly all score the same" or "too many note
updates in a broken format", the two sampling temperatures (`NOTES.BRANCH_TEMP`, `SETTLE.TRAIN_TEMP`
in `config.py`) need new values for Gemma: they were picked on Qwen.
