# Co-Adapt (E6): trained adapters and inference code

Adapters are in `runs/E6/ckpt/best/`:
- `router`: Qwen/Qwen3-4B (notes and next speaker)
- `agent`: Qwen/Qwen3-8B (participants)
- `dm`: Qwen/Qwen3-8B (final settlement)

The base models download from Hugging Face on the first run.

```bash
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
export E4_VRAM_GIB=76          # GPU memory to use, in GiB
python evaluate.py baseline    # untrained
python evaluate.py trained     # with the adapters
python report.py
```

`data/test.json` is our test set. Replace it with the OOD data in the same format, with `eval_group` set to
`"unseen"`. Results go to `runs/E6/eval/` and `runs/E6/report/`. Keep `config.py` and `prompts.py` as they are.
