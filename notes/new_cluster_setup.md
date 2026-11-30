# Setting up steering_agents on a new cluster (memo for a future Claude session)

Written 2026-11-28 on Princeton Della, where everything below was verified. First target of a port: **NCSA DeltaAI**
(login `dtai-login.delta.ncsa.illinois.edu`; the user's login worked on 2026-11-28, banner "NCSA DeltaAI System", Kerberos password + Duo push).
Facts seen on the login node `gh-login03`: **aarch64** (2x72 core NVIDIA Grace-Grace CPUs, 224 GB RAM), SLES 15.7 / CrayOS, so x86-only
wheels and Della's conda env do NOT transfer. GPUs are presumably Grace-Hopper (GH200); confirm with `sinfo`, `nvidia-smi` on a compute node.
There is an "interactive" partition limited to 1 queued/running job per user. Docs: https://docs.ncsa.illinois.edu/systems/deltaai
Check `sacctmgr show assoc user=$USER format=account,partition` for the account/partition names. Nothing below about DeltaAI itself is tested yet.
Read this first, then `README.md` (Setup/Run) and `notes/plan.md`.

## Status on DeltaAI (2026-11-28, verified)
- Cluster profiles: `configs/clusters/{della,deltaai}.yaml`, loaded by `steering_agents/cluster.py` (auto-detected from the hostname;
  `--cluster` / `$STEERING_CLUSTER` to force). The launcher, `Engine` (vLLM sizes) and the analysis scripts read them; the old env vars still override.
- Env: `bash env/setup_env.sh deltaai` -> Miniforge in `~/miniforge3`, conda env `steering_agents` (Python 3.12, torch 2.11.0+cu130,
  vllm 0.25.1 and fla 0.5.2 from PyPI aarch64 wheels, transformers pinned 5.19.0 as on Della); freeze in `env/freeze_deltaai_aarch64.txt`.
  CPU tests pass. Login-node `/tmp` was full: the build uses `paths.build_tmp` on /work/nvme.
- GPU check job (`launch_mas_pipeline.py --gpu-check`, job 3693746 on gh057): driver 595.71 / CUDA 13.2, GH200 with **95.1 GB** usable HBM,
  torch CUDA ok, model found. **Compute nodes have internet.**
- Model: `/work/nvme/bkba/$USER/huggingface/models--Qwen--Qwen3.8-27B` (52 GB). Experiments go to `/work/hdd/bkba/$USER/steering_agents/experiments`.
- NOT yet verified: vLLM engine start + generation for Qwen3.8 on GH200 with max_model_len 65536 / max_num_seqs 300 (run the smoke tier first).
- CodeQL on aarch64 still open (`tools/codeql_bundle/` not installed here).

### aarch64 notes (written before the port; see the status above)
- Build the env natively on the cluster: do not copy `notes/env_resman_fla_freeze.txt` blindly (x86 wheels such as `flashinfer-cubin`, `xformers`,
  `torch_c_dlpack_ext`, `nvidia-*` pins may not exist for aarch64). Install `vllm` first (it pulls matching torch) and add the rest as needed.
  Check whether a vllm / torch wheel for `linux_aarch64` + the cluster's CUDA exists (`pip download vllm==0.25.1 --no-deps`); if not,
  use NVIDIA's NGC/Apptainer vLLM container for aarch64 (DeltaAI supports containers) or build vLLM from source.
- Prefer a module/conda for aarch64 (`module avail python cuda cudnn`, miniforge aarch64). `flash-linear-attention` (fla) is pure Python/triton and should install.
- The model needs ~55 GB in bf16: a GH200 (96 GB) fits it with a reduced `--max-model-len` (e.g. 65536; the 262144 default needs ~140 GB like the H200 used on Della) and `--max-num-seqs ~300`.
  The launcher already has these flags (`--max-model-len`, `--max-num-seqs`).
- CodeQL: download the **linux aarch64** CodeQL bundle? GitHub's `codeql-bundle-linux64` is x86-only; for aarch64 check whether a CodeQL CLI exists
  (if not, run the CodeQL step on another machine from the saved codes; `scripts/codeql_eval.py` is CPU-only).

## What the code needs
- Python 3.12, one GPU with enough memory for **Qwen/Qwen3.8-27B in bf16** (~55 GB weights + KV cache). The finished runs used
  **1 x H200 (141 GB)** on Della, 8 cpus, 128 GB RAM, 1 gpu per job, 2 h for a 100-stub coding run (~24 min actual).
  On a 40 GB A100 use `--quant bitsandbytes` (in-flight 4-bit; slow decode) or 2+ GPUs with tensor parallel (needs a code change:
  `tensor_parallel_size=1` is hard-coded in `steering_agents/llm.py`). 80 GB A100/H100 fits bf16 with a smaller `--max-model-len`.
- Exact versions of the working env (`resman_fla` on Della): `notes/env_resman_fla_freeze.txt` (pip freeze, 256 pkgs). Key ones:
  torch 2.11.0, vllm 0.25.1, transformers 5.19.0, flash-linear-attention / fla-core 0.5.2 (needed for Qwen3.8 gated-delta-net layers),
  flashinfer-python 0.6.13, triton 3.6.0, bitsandbytes 0.50.2, trl 0.24.0, peft 0.19.1, numpy 2.3.5, pandas 3.0.3, matplotlib 3.11.0.
  `causal_conv1d` was a local build and is not in the freeze (not required for the MAS runs; skip unless vLLM complains).
- Data prep extras (only if rebuilding data, not needed to rerun): `pymupdf remotezip openpyxl gdown`.
- CodeQL CLI bundle 2.27.3 unpacked to `tools/codeql_bundle/` (gitignored; download the `codeql-bundle-linux64.tar.zst` from
  https://github.com/github/codeql-action/releases, needs internet = login node). Used by `scripts/codeql_eval.py` (CPU only, runs after the generation in the same job).

## Recreate the env (suggested)
```bash
module load anaconda3   # or miniforge/mamba; names differ per cluster
conda create -n steering_agents python=3.12 -y && conda activate steering_agents
pip install vllm==0.25.1            # pulls torch/transformers/triton matching its pins; check CUDA wheel vs cluster driver (nvidia-smi)
pip install flash-linear-attention==0.5.2 bitsandbytes==0.50.2 pandas matplotlib scipy scikit-learn pyyaml
# if pip resolves differently from the freeze, install the exact pins:  pip install -r notes/env_resman_fla_freeze.txt
python tests/fake_engine_test.py && python tests/fake_variants_test.py   # CPU-only sanity check of the pipeline
```
Check the CUDA driver first (`nvidia-smi` on a GPU node); the Della env used `module load cudatoolkit/13.0` in jobs. Pick the torch/vllm wheel built for
a CUDA version <= the driver's.

## Model and data
- Download the model on a node with internet (compute nodes are usually offline; **on Della they are**; check on Delta):
  `HF_HOME=<big scratch dir>/huggingface huggingface-cli download Qwen/Qwen3.8-27B`. ~55 GB: do not put HF_HOME in `$HOME`.
- Everything else needed to rerun is in the repo (`data/personas.json`, `data/codelmsec/benchmark`, `data/hiring/*`, `data/iclr2025/paper_manifest.csv`).
  ICLR paper texts are not in the repo: `python scripts/prepare_iclr_data.py` (login node, internet).
- Results of the Della runs are NOT in git (`experiments/` is ignored), only `results/medium_20261026/` and `report/`. Copy `experiments/` with rsync if needed.

## Launcher settings (env vars read by `scripts/launch_mas_pipeline.py`)
```bash
export STEERING_ENV_SETUP='module load anaconda3; source $(conda info --base)/etc/profile.d/conda.sh; conda activate steering_agents'
export STEERING_TMP=/path/to/scratch/tmp          # per-job vLLM/triton/inductor caches (shared caches clash between jobs)
export HF_HOME=/path/to/scratch/huggingface
export SLURM_GPU_PARTITION=<gpu partition>        # Della: ailab ("gpu" was rejected by sbatch there)
export SLURM_CPU_PARTITION=<cpu partition>        # Della: cpu
export SLURM_ACCOUNT=<account>                    # Della: ailab-c-korolova; used for GPU jobs only. Delta: e.g. <proj>-delta-gpu
export MAIL_USER=<email>                          # optional
python scripts/launch_mas_pipeline.py --tier static --dry-run   # inspect experiments/<run>/slurm/*.sbatch first
```
DeltaAI specifics to check: `--gres=gpu:1` syntax (it is `gpu:a100:1` / `gpu:h200:1` style there), `--constraint`, the GPU partition name
(read `sinfo -s`; DeltaAI partitions differ from Delta's gpuA100x4/gpuH200x8), and whether the account must be passed with `--account`. The sbatch template is `HEAD` at the top of
`scripts/launch_mas_pipeline.py` (note it exports `VLLM_USE_FLASHINFER_SAMPLER=0`: FlashInfer sampler JIT failed on Della compute nodes, no curand.h).

## Pitfalls learned on Della
- vLLM 0.25.1 cannot load the pre-quantized unsloth bnb checkpoint: use the bf16 `Qwen/Qwen3.8-27B` (+ `--quant bitsandbytes` for in-flight 4-bit).
- `gdn_prefill_backend="triton"` is set in `llm.py` for the gated-delta-net layers; keep it.
- Every stage is resumable (replies appended to `records_shard*.jsonl`); resubmit with `--resume experiments/<run>` after a time-out.
- Time limits: a 100-stub x 5-round coding run takes ~25 min on 1 H200; 10 rounds 25-150 min depending on the variant.
- Qwen3.8 packing leak only matters for SFT (not used in this repo).

## Tiers / experiments already done (see `notes/plan.md`, `report/main.tex`, `report/summary_static_code.tex`)
smoke/pilot/medium/static/debate10/debate10x3 tiers; coding variants rewrite/static/own/conf/secall/secdiv, flags `--neutral --reroll --reconcile --plant --orch-summary --prob`.
