#!/bin/bash
#SBATCH --job-name=healthcare_qwen38_profile.thicket_profile_0of4 --nodes=1 --ntasks-per-node=1 --cpus-per-task=8 --mem=200G --time=2:00:00 --partition=ghx4 --account=bkba-dtai-gh
#SBATCH --gres=gpu:1
#SBATCH --gpu-bind=closest
#SBATCH --output=/work/hdd/bkba/bturbal/steering_agents/experiments/healthcare_qwen38_profile_20261218_005945/logs/thicket_profile_0of4_%j.out --error=/work/hdd/bkba/bturbal/steering_agents/experiments/healthcare_qwen38_profile_20261218_005945/logs/thicket_profile_0of4_%j.err
# cluster profile: deltaai
cd /u/bturbal/steering_agents
source "/u/bturbal/miniforge3/etc/profile.d/conda.sh"; conda activate steering_agents
CACHE_ROOT=/tmp/steering_${SLURM_JOB_ID:-local}_${SLURM_STEP_ID:-0}   # step id: several runs can share one job
export TMPDIR="$CACHE_ROOT/tmp" VLLM_CACHE_ROOT="$CACHE_ROOT/vllm" TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/torch_inductor" TRITON_CACHE_DIR="$CACHE_ROOT/triton" XDG_CACHE_HOME="$CACHE_ROOT/xdg"
mkdir -p "$TMPDIR" "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$XDG_CACHE_HOME"
export HF_HOME=/work/nvme/bkba/bturbal/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 STEERING_CLUSTER=deltaai
export VLLM_USE_FLASHINFER_SAMPLER=0   # FlashInfer sampler JIT fails on compute nodes (no curand.h)
timeout -s TERM 110m python scripts/thicket_profile.py --config /u/bturbal/steering_agents/configs/thicket/healthcare_qwen38_profile.yaml --out-dir /work/hdd/bkba/bturbal/steering_agents/experiments/healthcare_qwen38_profile_20261218_005945/profile --shard 0/4 --max-model-len 262144 --max-num-seqs 300
