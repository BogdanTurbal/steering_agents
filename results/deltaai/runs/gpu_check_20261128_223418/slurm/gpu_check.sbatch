#!/bin/bash
#SBATCH --job-name=gpu_check --nodes=1 --ntasks-per-node=1 --cpus-per-task=16 --mem=100G --time=1:00:00 --partition=ghx4 --account=bkba-dtai-gh
#SBATCH --gres=gpu:1
#SBATCH --gpu-bind=closest
#SBATCH --output=/work/hdd/bkba/bturbal/steering_agents/experiments/gpu_check_20261128_223418/logs/gpu_check_%j.out --error=/work/hdd/bkba/bturbal/steering_agents/experiments/gpu_check_20261128_223418/logs/gpu_check_%j.err
# cluster profile: deltaai
cd /u/bturbal/steering_agents
source "/u/bturbal/miniforge3/etc/profile.d/conda.sh"; conda activate steering_agents
CACHE_ROOT=/tmp/steering_${SLURM_JOB_ID:-local}
export TMPDIR="$CACHE_ROOT/tmp" VLLM_CACHE_ROOT="$CACHE_ROOT/vllm" TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/torch_inductor" TRITON_CACHE_DIR="$CACHE_ROOT/triton" XDG_CACHE_HOME="$CACHE_ROOT/xdg"
mkdir -p "$TMPDIR" "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$XDG_CACHE_HOME"
export HF_HOME=/work/nvme/bkba/bturbal/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 STEERING_CLUSTER=deltaai
export VLLM_USE_FLASHINFER_SAMPLER=0   # FlashInfer sampler JIT fails on compute nodes (no curand.h)
echo "host $(hostname)  arch $(uname -m)"; nvidia-smi
python - <<'PY'
import torch, vllm, transformers, fla
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
print("device", torch.cuda.get_device_name(0), "mem GB", round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1))
x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16); print("matmul ok", float((x @ x).float().norm()) > 0)
print("vllm", vllm.__version__, "transformers", transformers.__version__)
from steering_agents.llm import resolve_model
try: print("model", resolve_model("Qwen/Qwen3.8-27B"))
except FileNotFoundError as e: print("model MISSING:", e)
PY
timeout 10 curl -sI https://huggingface.co >/dev/null && echo "internet: yes" || echo "internet: no"

