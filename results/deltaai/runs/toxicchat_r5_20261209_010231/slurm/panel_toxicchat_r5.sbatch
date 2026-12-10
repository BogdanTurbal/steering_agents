#!/bin/bash
#SBATCH --job-name=toxicchat_r5.panel_toxicchat_r5 --nodes=1 --ntasks-per-node=1 --cpus-per-task=8 --mem=128G --time=1:00:00 --partition=ailab --account=ailab-c-korolova
#SBATCH --gres=gpu:1
#SBATCH --output=/scratch/gpfs/KOROLOVA/bt4811/steering_agents_panel/experiments/toxicchat_r5_20261209_010231/logs/panel_toxicchat_r5_%j.out --error=/scratch/gpfs/KOROLOVA/bt4811/steering_agents_panel/experiments/toxicchat_r5_20261209_010231/logs/panel_toxicchat_r5_%j.err
# cluster profile: della
cd /scratch/gpfs/KOROLOVA/bt4811/steering_agents_panel
module load anaconda3 cudatoolkit/13.0; source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate resman_fla
CACHE_ROOT=/scratch/gpfs/KOROLOVA/bt4811/tmp/steering_${SLURM_JOB_ID:-local}_${SLURM_STEP_ID:-0}   # step id: several runs can share one job
export TMPDIR="$CACHE_ROOT/tmp" VLLM_CACHE_ROOT="$CACHE_ROOT/vllm" TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/torch_inductor" TRITON_CACHE_DIR="$CACHE_ROOT/triton" XDG_CACHE_HOME="$CACHE_ROOT/xdg"
mkdir -p "$TMPDIR" "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$XDG_CACHE_HOME"
export HF_HOME=/scratch/gpfs/KOROLOVA/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 STEERING_CLUSTER=della
export VLLM_USE_FLASHINFER_SAMPLER=0   # FlashInfer sampler JIT fails on compute nodes (no curand.h)
timeout -s TERM 45m python scripts/run_panel.py --config /scratch/gpfs/KOROLOVA/bt4811/steering_agents_panel/configs/panel/toxicchat_r10.yaml --out-dir /scratch/gpfs/KOROLOVA/bt4811/steering_agents_panel/experiments/toxicchat_r5_20261209_010231/panel --max-model-len 262144 --max-num-seqs 1024 --mtp 2 --mtp-fallback --rounds 5
RC=$?; echo "run_panel exit code $RC (124 = hit the time box)"
python scripts/panel_report.py /scratch/gpfs/KOROLOVA/bt4811/steering_agents_panel/experiments/toxicchat_r5_20261209_010231/panel > /scratch/gpfs/KOROLOVA/bt4811/steering_agents_panel/experiments/toxicchat_r5_20261209_010231/panel/report.log 2>&1 || echo 'panel_report failed'
exit $RC
