# Run commands: the six baselines

Every command uses the default settings, which are the chosen ones. Run the steps in order.
Start each section from `new_baselines/`.

## 0. A new Vast.ai instance

Rent it with a PyTorch template and at least 150 GB of disk: 37 GB are models, the rest is for
checkpoints and results. Vast shows the port and address for SSH.

**On your laptop**, in the folder that holds `new_baselines`, pack it and send it:

```powershell
tar --exclude=runs --exclude=__pycache__ -czf nb.tgz new_baselines
scp -P PORT nb.tgz root@ADDRESS:/workspace/
```

**On the instance:**

```bash
cd /workspace && tar -xzf nb.tgz && cd new_baselines
tmux new -s csa          # survives a closed connection; skip it if Vast already opened tmux
python -m venv /workspace/env && source /workspace/env/bin/activate
pip install -r requirements-vllm.txt
python download_models.py                         # about 37 GB, to /workspace/models
python -m common.selftest
python ppdpp/smoke_test.py
for d in epo sotopia_tom sotopia_omega sotopia_rl dat; do (cd $d && python selftest.py && python smoke_test.py) || echo "FAILED $d"; done
python test_vllm.py                               # vLLM behind every baseline, with a stand-in
python test_vllm.py --model Qwen/Qwen3-8B         # the real vLLM on this GPU, and its speed
```

If `/workspace` is not the large disk, `export MODELS_DIR=/path/to/models` before the download and
before every run.

vLLM writes the replies wherever no language model is being trained; the steps use it by themselves.
`export LLM_ENGINE=transformers` turns it off. After a new login: `source /workspace/env/bin/activate`.

**On a machine with conda** (instead of `python -m venv`):

```bash
conda create -n csa python=3.11 -y && conda activate csa
pip install -r requirements-vllm.txt
```

## Everything

```bash
python run_all.py --name trial --limit 20         # short trial
python run_all.py                                 # everything
python run_all.py --list                          # what is finished
python run_all.py --only ppdpp epo                # some baselines only
```

Started again, the same command goes on where it stopped. Output: `run_logs/<name>/<job>.log`.

**Copy the results before you destroy the instance: destroying it deletes them.** On the instance:

```bash
cd /workspace && tar -czf results.tgz new_baselines/*/runs new_baselines/run_logs
```

On your laptop:

```powershell
scp -P PORT root@ADDRESS:/workspace/results.tgz .
```

With one GPU the jobs run one after another. The sections below are the same steps by hand.
Add `--limit 20 --run_name trial` for a quick trial of one step, and delete trial runs before the
real ones: some steps use the latest finished run.

## 1. PPDPP

```bash
python ppdpp/step1_make_sft_data.py
python ppdpp/step2_sft.py
python ppdpp/step3_rl.py
python ppdpp/step4_evaluate.py --policy rl
python ppdpp/step4_evaluate.py --policy sft       # warm start only
python ppdpp/step4_evaluate.py --policy none      # control
```

## 2. EPO

```bash
cd epo
python step1_collect.py
python step2_rewards.py
python step3_train.py
python step4_evaluate.py --policy rl
python step4_evaluate.py --policy base            # untrained strategist
python step4_evaluate.py --policy none            # control
```

## 3. Sotopia-ToM

```bash
cd sotopia_tom
python step1_prompt_arms.py
python step2_coach.py
python step3_belief.py
python step4_evaluate.py --arm tom_belief
python step4_evaluate.py --arm tom_coach
python step4_evaluate.py --arm cot
python step4_evaluate.py --arm basic
python step4_evaluate.py --arm none               # control
```

## 4. SOTOPIA-Ω

Step 1 runs Qwen3.5-9B on your GPU; no API is called.

```bash
cd sotopia_omega
python step1_generate.py --corpus dsi
python step2_train.py --corpus_run dsi
python step3_validate.py --train_run dsi
python step4_evaluate.py --arm student --train_run dsi
python step4_evaluate.py --arm untrained          # control
```

For the Raw control, repeat steps 1–4 with `raw` in place of `dsi`, or `run_all.py --raw`.

## 5. Sotopia-RL

```bash
cd sotopia_rl
python step1_collect.py --run_name episodes
python step2_train.py --run_name sotopia_rl --collect_run episodes
python step3_validate.py --train_run sotopia_rl
python step4_evaluate.py --arm grpo --train_run sotopia_rl
python step4_evaluate.py --arm bc --train_run sotopia_rl    # cloning only
python step4_evaluate.py --arm untrained          # control
```

The Goal-RL row:

```bash
python step2_train.py --run_name goal_rl --collect_run episodes --stages rm,grpo --bc_from sotopia_rl --weights 1,0,0
python step4_evaluate.py --arm grpo --train_run goal_rl
```

## 6. DAT

```bash
cd dat
python step1_selfclone.py --run_name selfclone
python step2_rl.py --run_name dat --clone_run selfclone
python step3_validate.py --rl_run dat
python step4_evaluate.py --arm dat --rl_run dat
python step4_evaluate.py --arm selfclone --rl_run dat       # cloned prefix, no RL
python step4_evaluate.py --arm unsteered          # control
```
