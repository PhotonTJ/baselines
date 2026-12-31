#!/bin/bash
# setup.sh - one-time setup for E6_gemma on PARAM Rudra. On the LOGIN node (internet, no GPU), in tmux.
# Safe to re-run: finished steps are skipped.
#
#   export HF_TOKEN=...      # needed for the download only; never write it into a file
#   bash ~/EXP/E6_gemma/param/setup.sh 2>&1 | tee ~/EXP/E6_gemma/param/setup.log
#
# The token's account must have accepted the Gemma licence on BOTH cards:
#   huggingface.co/google/gemma-3-4b-it   huggingface.co/google/gemma-3-12b-it
# Must end with "E6_gemma setup complete". It reuses the env of E1-E4 (coadapt_env, cloned from
# vllm_env if missing; torch and transformers are never changed) and downloads ~33 GB of models.

set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR="$(dirname "$HERE")"
BASE_ENV="${BASE_ENV:-vllm_env}"
ENV_PREFIX="${ENV_PREFIX:-/scratch/$USER/envs/coadapt_env}"
export HF_HOME="${HF_HOME:-/scratch/$USER/hf_cache}"
say() { echo "[$(date '+%F %T')] $*"; }
die() { say "E6_gemma setup FAILED: $*"; exit 1; }

# ---- 1. the env ----
source /home/apps/MLDL/DL-CondaPy3/etc/profile.d/conda.sh || die "conda"
if [ ! -x "$ENV_PREFIX/bin/python" ]; then
    say "cloning $BASE_ENV -> $ENV_PREFIX (several minutes)"
    mkdir -p "$(dirname "$ENV_PREFIX")"
    conda create -y -p "$ENV_PREFIX" --clone "$BASE_ENV" || die "clone"
fi
conda activate "$ENV_PREFIX" || die "activate $ENV_PREFIX"
python - <<'PY' || die "package versions"
import accelerate, peft, tokenizers, torch, transformers
print("torch", torch.__version__, "| transformers", transformers.__version__, "| peft",
      peft.__version__, "| accelerate", accelerate.__version__)
v = tuple(int(x) for x in transformers.__version__.split(".")[:2])
# 4.56: the dynamic cache keeps only the window on Gemma's sliding layers
assert (4, 56) <= v < (5, 0), "need transformers 4.56 - 4.x"
from transformers import Gemma3ForCausalLM, Gemma3ForConditionalGeneration
PY

# ---- 2. models ----
mkdir -p "$HF_HOME"; say "disk: $(df -h "$HF_HOME" | tail -1)"
python - <<'PY' || die "model download (HF_TOKEN set? licence accepted on both model cards?)"
from huggingface_hub import snapshot_download
for m in ("google/gemma-3-4b-it", "google/gemma-3-12b-it"):
    try:
        snapshot_download(m, local_files_only=True)
        print("in the cache:", m, flush=True)
    except Exception:
        print("download", m, flush=True)
        snapshot_download(m)
PY

# ---- 3. tokenizer and template, offline as on the GPU node; then the text-only checks ----
cd "$EXP_DIR" || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -B - <<'PY' || die "tokenizer / chat template"
from transformers import AutoTokenizer
import config, gemma
for m in (config.ROUTER.MODEL, config.AGENT.MODEL):
    tok = gemma.setup_tokenizer(AutoTokenizer.from_pretrained(m), m)
    # the router's choice is read off one token: the digit of the agent id
    for i in range(1, 10):
        a = tok('{"next_agent": "A', add_special_tokens=False).input_ids
        b = tok('{"next_agent": "A' + str(i), add_special_tokens=False).input_ids
        d = tok(str(i), add_special_tokens=False).input_ids
        assert len(d) == 1 and b == a + d, "A{} is not split as A + digit".format(i)
print("tokenizers ok")
PY
python -B check.py || die "check.py"
TOKJSON="$(ls "$HF_HOME"/hub/models--google--gemma-3-12b-it/snapshots/*/tokenizer.json | head -1)"
python -B token_lengths.py "$TOKJSON" \
    || die "token_lengths.py: some prompts are longer than the limits in config.py"
say "E6_gemma setup complete. env=$ENV_PREFIX HF_HOME=$HF_HOME"
