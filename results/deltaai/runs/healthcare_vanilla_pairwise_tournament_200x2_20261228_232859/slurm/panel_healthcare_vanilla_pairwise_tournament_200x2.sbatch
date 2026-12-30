#!/bin/bash
#SBATCH --job-name=healthcare_vanilla_pairwise_tournament_200x2.panel_healthcare_vanilla_pairwise_tournament_200x2 --nodes=1 --ntasks-per-node=1 --cpus-per-task=16 --mem=160G --time=4:00:00 --constraint=gpu80 --account=ailab-c-korolova
#SBATCH --gres=gpu:2
#SBATCH --output=/scratch/gpfs/KOROLOVA/bt4811/steering_agents_protocols/experiments/healthcare_vanilla_pairwise_tournament_200x2_20261228_232859/logs/panel_healthcare_vanilla_pairwise_tournament_200x2_%j.out --error=/scratch/gpfs/KOROLOVA/bt4811/steering_agents_protocols/experiments/healthcare_vanilla_pairwise_tournament_200x2_20261228_232859/logs/panel_healthcare_vanilla_pairwise_tournament_200x2_%j.err
# cluster profile: della_a100
cd /scratch/gpfs/KOROLOVA/bt4811/steering_agents_protocols
module load anaconda3/2025.6 cudatoolkit/13.0; source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate resman_fla
CACHE_ROOT=/scratch/gpfs/KOROLOVA/bt4811/tmp/steering_${SLURM_JOB_ID:-local}_${SLURM_STEP_ID:-0}   # step id: several runs can share one job
export TMPDIR="$CACHE_ROOT/tmp" VLLM_CACHE_ROOT="$CACHE_ROOT/vllm" TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/torch_inductor" TRITON_CACHE_DIR="$CACHE_ROOT/triton" XDG_CACHE_HOME="$CACHE_ROOT/xdg"
mkdir -p "$TMPDIR" "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$XDG_CACHE_HOME"
export HF_HOME=/scratch/gpfs/KOROLOVA/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 STEERING_CLUSTER=della_a100
export VLLM_USE_FLASHINFER_SAMPLER=0   # FlashInfer sampler JIT fails on compute nodes (no curand.h)
CUDA_VISIBLE_DEVICES=0 timeout -s TERM 225m python scripts/run_panel.py --config /scratch/gpfs/KOROLOVA/bt4811/steering_agents_protocols/configs/panel/protocols_200x2/healthcare_vanilla_pairwise_tournament_200x2.yaml --out-dir /scratch/gpfs/KOROLOVA/bt4811/steering_agents_protocols/experiments/healthcare_vanilla_pairwise_tournament_200x2_20261228_232859/panel --max-model-len 65536 --max-num-seqs 300 --seed-r0 /scratch/gpfs/KOROLOVA/bt4811/steering_agents_thicket/experiments/healthcare_vanilla_debate_confirm200x2_20261228_053716/panel --shard 0/2 > /scratch/gpfs/KOROLOVA/bt4811/steering_agents_protocols/experiments/healthcare_vanilla_pairwise_tournament_200x2_20261228_232859/logs/shard0of2_${SLURM_JOB_ID}.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 timeout -s TERM 225m python scripts/run_panel.py --config /scratch/gpfs/KOROLOVA/bt4811/steering_agents_protocols/configs/panel/protocols_200x2/healthcare_vanilla_pairwise_tournament_200x2.yaml --out-dir /scratch/gpfs/KOROLOVA/bt4811/steering_agents_protocols/experiments/healthcare_vanilla_pairwise_tournament_200x2_20261228_232859/panel --max-model-len 65536 --max-num-seqs 300 --seed-r0 /scratch/gpfs/KOROLOVA/bt4811/steering_agents_thicket/experiments/healthcare_vanilla_debate_confirm200x2_20261228_053716/panel --shard 1/2 > /scratch/gpfs/KOROLOVA/bt4811/steering_agents_protocols/experiments/healthcare_vanilla_pairwise_tournament_200x2_20261228_232859/logs/shard1of2_${SLURM_JOB_ID}.log 2>&1 &
RC=0; for p in $(jobs -p); do wait $p || RC=$?; done
echo "run_panel exit code $RC (124 = hit the time box); shard logs in logs/shard*.log"
python scripts/panel_report.py /scratch/gpfs/KOROLOVA/bt4811/steering_agents_protocols/experiments/healthcare_vanilla_pairwise_tournament_200x2_20261228_232859/panel > /scratch/gpfs/KOROLOVA/bt4811/steering_agents_protocols/experiments/healthcare_vanilla_pairwise_tournament_200x2_20261228_232859/panel/report.log 2>&1 || echo 'panel_report failed'
exit $RC
