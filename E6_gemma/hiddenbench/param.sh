#!/bin/bash
# param.sh - HiddenBench on PARAM Rudra, inside a GPU hold, after param/run.sh has finished training.
#   JOBID=<your hold> bash ~/EXP/E6_gemma/hiddenbench/param.sh [options of hb_run.py]
# CARD=1 picks the other card. The whole card must be free. Run it again to resume.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export JOBID="${JOBID:?set JOBID to your GPU hold}" CARD="${CARD:-}"
export ENV_PREFIX="${ENV_PREFIX:-/scratch/$USER/envs/coadapt_env}"
NODE="$(squeue -j "$JOBID" -h -o %N 2>/dev/null)"
[ -n "$NODE" ] || { echo "job $JOBID is not running (squeue --me)"; exit 1; }
if [ "$(hostname -s)" != "$NODE" ]; then
    [ -n "${TMUX:-}" ] || echo "WARNING: not inside tmux - the run dies if this ssh session closes"
    exec srun --jobid="$JOBID" --overlap --unbuffered bash "$HERE/param.sh" "$@"
fi
exec 9>"/tmp/e6_gemma_$USER.lock"           # the same lock as param/run.sh
flock -n 9 || { echo "E6_gemma is already running on this node"; exit 1; }
source /home/apps/MLDL/DL-CondaPy3/etc/profile.d/conda.sh
conda activate "$ENV_PREFIX" || exit 1
export HF_HOME="${HF_HOME:-/scratch/$USER/hf_cache}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CARDS="${CARD:-${CUDA_VISIBLE_DEVICES:-0}}"
export CUDA_VISIBLE_DEVICES="${CARDS%%,*}"
cd "$HERE/.." || exit 1
python hiddenbench/hb_check.py || exit 3
python -u hiddenbench/hb_run.py "$@" 2>&1 | tee -a "$HERE/run.log"
exit "${PIPESTATUS[0]}"
