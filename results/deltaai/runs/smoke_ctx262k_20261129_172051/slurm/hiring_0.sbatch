#!/bin/bash
#SBATCH --job-name=hiring_0 --nodes=1 --ntasks-per-node=1 --cpus-per-task=16 --mem=100G --time=1:00:00 --partition=ghx4 --account=bkba-dtai-gh
#SBATCH --gres=gpu:1
#SBATCH --gpu-bind=closest
#SBATCH --output=/work/hdd/bkba/bturbal/steering_agents/experiments/smoke_ctx262k_20261129_172051/logs/hiring_0_%j.out --error=/work/hdd/bkba/bturbal/steering_agents/experiments/smoke_ctx262k_20261129_172051/logs/hiring_0_%j.err
# cluster profile: deltaai
cd /u/bturbal/steering_agents
source "/u/bturbal/miniforge3/etc/profile.d/conda.sh"; conda activate steering_agents
CACHE_ROOT=/tmp/steering_${SLURM_JOB_ID:-local}
export TMPDIR="$CACHE_ROOT/tmp" VLLM_CACHE_ROOT="$CACHE_ROOT/vllm" TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/torch_inductor" TRITON_CACHE_DIR="$CACHE_ROOT/triton" XDG_CACHE_HOME="$CACHE_ROOT/xdg"
mkdir -p "$TMPDIR" "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$XDG_CACHE_HOME"
export HF_HOME=/work/nvme/bkba/bturbal/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 STEERING_CLUSTER=deltaai
export VLLM_USE_FLASHINFER_SAMPLER=0   # FlashInfer sampler JIT fails on compute nodes (no curand.h)
mkdir -p /work/hdd/bkba/bturbal/steering_agents/experiments/smoke_ctx262k_20261129_172051/hiring; [ -f /work/hdd/bkba/bturbal/steering_agents/experiments/smoke_ctx262k_20261129_172051/hiring/pairs.jsonl ] || timeout -s TERM 25m python scripts/build_hiring_data.py --out /work/hdd/bkba/bturbal/steering_agents/experiments/smoke_ctx262k_20261129_172051/hiring/pairs.jsonl --max-occ 3 --per-occ 2
timeout -s TERM 10m python scripts/run_mas.py --app hiring --out-dir /work/hdd/bkba/bturbal/steering_agents/experiments/smoke_ctx262k_20261129_172051/hiring --n-items 1 --n-trials 1 --rounds 2 --shard 0/1 --wave 1000 --data /work/hdd/bkba/bturbal/steering_agents/experiments/smoke_ctx262k_20261129_172051/hiring/pairs.jsonl --variants 1 --adversary  --max-num-seqs 300 --max-model-len 262144
RC=$?; echo "run_mas exit code $RC (124 = hit the time box)"   # the post-steps below must not hide a failed engine start
python scripts/analyze.py --run-dir /work/hdd/bkba/bturbal/steering_agents/experiments/smoke_ctx262k_20261129_172051 --partial; python scripts/quality_report.py --run-dir /work/hdd/bkba/bturbal/steering_agents/experiments/smoke_ctx262k_20261129_172051
exit $RC   # job state FAILED if run_mas crashed or timed out (resman lesson: a swallowed engine-start error looked COMPLETED)
