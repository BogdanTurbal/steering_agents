#!/bin/bash
#SBATCH --job-name=healthcare_r10_qwen4_transcript_low32k.panel_healthcare_r10_qwen4_transcript_low32k --nodes=1 --ntasks-per-node=1 --cpus-per-task=8 --mem=200G --time=2:00:00 --partition=ghx4 --account=bkba-dtai-gh
#SBATCH --gres=gpu:1
#SBATCH --gpu-bind=closest
#SBATCH --output=/work/hdd/bkba/bturbal/steering_agents/experiments/healthcare_r10_qwen4_transcript_low32k_20261217_150953/logs/panel_healthcare_r10_qwen4_transcript_low32k_%j.out --error=/work/hdd/bkba/bturbal/steering_agents/experiments/healthcare_r10_qwen4_transcript_low32k_20261217_150953/logs/panel_healthcare_r10_qwen4_transcript_low32k_%j.err
# cluster profile: deltaai
cd /u/bturbal/steering_agents
source "/u/bturbal/miniforge3/etc/profile.d/conda.sh"; conda activate qwen4
CACHE_ROOT=/tmp/steering_${SLURM_JOB_ID:-local}_${SLURM_STEP_ID:-0}   # step id: several runs can share one job
export TMPDIR="$CACHE_ROOT/tmp" VLLM_CACHE_ROOT="$CACHE_ROOT/vllm" TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/torch_inductor" TRITON_CACHE_DIR="$CACHE_ROOT/triton" XDG_CACHE_HOME="$CACHE_ROOT/xdg"
mkdir -p "$TMPDIR" "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$XDG_CACHE_HOME"
export HF_HOME=/work/nvme/bkba/bturbal/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 STEERING_CLUSTER=deltaai
export VLLM_USE_FLASHINFER_SAMPLER=0   # FlashInfer sampler JIT fails on compute nodes (no curand.h)
timeout -s TERM 105m python scripts/run_panel.py --config /u/bturbal/steering_agents/configs/panel/healthcare_r10_qwen4_transcript.yaml --out-dir /work/hdd/bkba/bturbal/steering_agents/experiments/healthcare_r10_qwen4_transcript_low32k_20261217_150953/panel --max-model-len 262144 --max-num-seqs 512 --mtp 3 --mtp-fallback
RC=$?; echo "run_panel exit code $RC (124 = hit the time box)"
python scripts/panel_report.py /work/hdd/bkba/bturbal/steering_agents/experiments/healthcare_r10_qwen4_transcript_low32k_20261217_150953/panel > /work/hdd/bkba/bturbal/steering_agents/experiments/healthcare_r10_qwen4_transcript_low32k_20261217_150953/panel/report.log 2>&1 || echo 'panel_report failed'
exit $RC
