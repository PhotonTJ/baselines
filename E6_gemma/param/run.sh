#!/bin/bash
# run.sh - the whole of E6_gemma on PARAM Rudra, inside an existing GPU hold. From login04, in tmux:
#
#   tmux new -A -s e6g
#   JOBID=<your hold> bash ~/EXP/E6_gemma/param/run.sh        (Ctrl+b, then d, to leave it running)
#
#   1. gpu_check.py   the longest inputs through every GPU step
#   2. rehearsal      all stages on 32/16 scenarios, with one deliberate crash
#   3. the real run   baseline -> training -> trained -> report
# The real run starts only if 1 and 2 pass. The same command, with a new JOBID if the hold ended,
# resumes from the last commit; 1 and 2 are repeated only if a .py file changed.
#
# Options (in front of the command):
#   JOBID=123456       required: the SLURM job holding the GPU (squeue --me)
#   CARD=0|1           use this card; default: the first of the hold's cards that is free enough
#   E4_VRAM_GIB=77     GPU memory PyTorch may use (nvidia-smi shows ~0.6 GiB more)
#   WAIT_HOURS=24      how long to wait for a free card
#   SKIP_CHECKS=1      go straight to step 3
#   ENV_PREFIX=/scratch/$USER/envs/coadapt_env

set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR="$(dirname "$HERE")"
JOBID="${JOBID:?set JOBID to your GPU hold, e.g. JOBID=123456 bash $0}"
export E4_VRAM_GIB="${E4_VRAM_GIB:-77}"
export JOBID CARD="${CARD:-}" WAIT_HOURS="${WAIT_HOURS:-24}" SKIP_CHECKS="${SKIP_CHECKS:-0}"
export ENV_PREFIX="${ENV_PREFIX:-/scratch/$USER/envs/coadapt_env}"

NODE="$(squeue -j "$JOBID" -h -o %N 2>/dev/null)"
[ -n "$NODE" ] || { echo "job $JOBID is not running (squeue --me)"; exit 1; }
if [ "$(hostname -s)" != "$NODE" ]; then
    [ -n "${TMUX:-}" ] || echo "WARNING: not inside tmux - the run dies if this ssh session closes"
    echo "joining job $JOBID on $NODE"
    exec srun --jobid="$JOBID" --overlap --unbuffered bash "$HERE/run.sh"
fi

LOG="$HERE/run.log"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

# Two copies would write into the same checkpoints. The lock is local to the node.
exec 9>"/tmp/e6_gemma_$USER.lock"
flock -n 9 || { echo "E6_gemma is already running on this node"; exit 1; }

source /home/apps/MLDL/DL-CondaPy3/etc/profile.d/conda.sh
conda activate "$ENV_PREFIX" || { log "FAILED: activate $ENV_PREFIX (run param/setup.sh)"; exit 1; }
export HF_HOME="${HF_HOME:-/scratch/$USER/hf_cache}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1      # the models come from setup.sh's download
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset E4_SMOKE
cd "$EXP_DIR" || exit 1

# ---- a card with enough free memory: CARD if given, else those SLURM gave the hold ----
CARDS="${CARD:-$(echo "${CUDA_VISIBLE_DEVICES:-0,1}" | tr ',' ' ')}"
need_mib=$(( ${E4_VRAM_GIB%.*} * 1024 + 600 ))
deadline=$(( $(date +%s) + WAIT_HOURS * 3600 ))
CHOSEN=""; polls=0
while [ -z "$CHOSEN" ]; do
    for c in $CARDS; do
        free=$(nvidia-smi --id="$c" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
        if [ "${free:-0}" -ge "$need_mib" ] 2>/dev/null; then CHOSEN=$c; break; fi
    done
    [ -n "$CHOSEN" ] && break
    [ "$(date +%s)" -lt "$deadline" ] || { log "no card had $need_mib MiB free within $WAIT_HOURS h"; exit 1; }
    [ $((polls % 10)) -eq 0 ] && log "waiting for $need_mib MiB free on card(s) $CARDS: $(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader | tr '\n' ' ')"
    polls=$((polls + 1)); sleep 60
done
export CUDA_VISIBLE_DEVICES="$CHOSEN"
log "START E6_gemma on $(hostname -s) card $CHOSEN, cap $E4_VRAM_GIB GiB (job $JOBID)"
nvidia-smi --id="$CHOSEN" --query-gpu=name,memory.total,memory.free --format=csv,noheader | tee -a "$LOG"

fresh() { [ -f "$1" ] && [ -z "$(find . -maxdepth 2 -name '*.py' -not -path './runs/*' -newer "$1")" ]; }
mkdir -p runs
if [ "$SKIP_CHECKS" != 1 ]; then
    if fresh runs/gpu_check.ok; then log "1/3 gpu check: already passed"; else
        log "1/3 gpu check"
        python -u param/gpu_check.py 2>&1 | tee "$HERE/gpu_check.log"
        [ "${PIPESTATUS[0]}" -eq 0 ] || { log "GPU CHECK FAILED (param/gpu_check.log): real run NOT started"; exit 3; }
        touch runs/gpu_check.ok
    fi
    if fresh runs/smoke.ok; then log "2/3 rehearsal: already passed"; else
        log "2/3 rehearsal (runs/E6_gemma_smoke; one crash in training is deliberate)"
        rm -rf runs/E6_gemma_smoke
        E4_SMOKE=1 python -u run.py 2>&1 | tee "$HERE/smoke.log"
        rc=${PIPESTATUS[0]}
        [ "$rc" -eq 0 ] || { log "REHEARSAL FAILED, exit $rc (param/smoke.log): real run NOT started"; exit 3; }
        python param/rehearsal_check.py 2>&1 | tee -a "$LOG"
        [ "${PIPESTATUS[0]}" -eq 0 ] || { log "real run NOT started (param/smoke.log)"; exit 3; }
        touch runs/smoke.ok
    fi
fi

log "3/3 the real run"
python -u run.py 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
log "END E6_gemma (exit code $rc)"
if [ "$rc" -eq 0 ]; then
    out="E6_gemma_results_$(date '+%Y%m%d_%H%M').tar.gz"
    tar czf "$out" --exclude=ckpt runs param/*.log && log "results packed: $EXP_DIR/$out"
    tar czf "${out/_results_/_adapters_}" -C runs/E6_gemma/ckpt best round4b \
        && log "adapters packed: $EXP_DIR/${out/_results_/_adapters_}"
fi
exit "$rc"
