#!/bin/bash
#SBATCH --job-name=healthcare_ac_greedy_debate_anon.panel_healthcare_ac_greedy_debate_anon --nodes=1 --ntasks-per-node=1 --cpus-per-task=8 --mem=110G --time=3:00:00 --constraint=gpu80 --account=ailab-c-korolova
#SBATCH --gres=gpu:1
#SBATCH --output=/scratch/gpfs/KOROLOVA/bt4811/steering_agents_thicket/experiments/healthcare_ac_greedy_debate_anon_20261220_231441/logs/panel_healthcare_ac_greedy_debate_anon_%j.out --error=/scratch/gpfs/KOROLOVA/bt4811/steering_agents_thicket/experiments/healthcare_ac_greedy_debate_anon_20261220_231441/logs/panel_healthcare_ac_greedy_debate_anon_%j.err
# cluster profile: della_a100
cd /scratch/gpfs/KOROLOVA/bt4811/steering_agents_thicket
module load anaconda3/2025.6 cudatoolkit/13.0; source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate resman_fla
CACHE_ROOT=/scratch/gpfs/KOROLOVA/bt4811/tmp/steering_${SLURM_JOB_ID:-local}_${SLURM_STEP_ID:-0}   # step id: several runs can share one job
export TMPDIR="$CACHE_ROOT/tmp" VLLM_CACHE_ROOT="$CACHE_ROOT/vllm" TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/torch_inductor" TRITON_CACHE_DIR="$CACHE_ROOT/triton" XDG_CACHE_HOME="$CACHE_ROOT/xdg"
mkdir -p "$TMPDIR" "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$XDG_CACHE_HOME"
export HF_HOME=/scratch/gpfs/KOROLOVA/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 STEERING_CLUSTER=della_a100
export VLLM_USE_FLASHINFER_SAMPLER=0   # FlashInfer sampler JIT fails on compute nodes (no curand.h)
timeout -s TERM 165m python scripts/run_panel.py --config /scratch/gpfs/KOROLOVA/bt4811/steering_agents_thicket/configs/panel/thicket/healthcare_ac_greedy_debate_anon.yaml --out-dir /scratch/gpfs/KOROLOVA/bt4811/steering_agents_thicket/experiments/healthcare_ac_greedy_debate_anon_20261220_231441/panel --max-model-len 65536 --max-num-seqs 300 --thicket-profile /scratch/gpfs/KOROLOVA/bt4811/steering_agents_thicket/results/deltaai/runs/healthcare_qwen38_profile_20261218_005945/profile
RC=$?; echo "run_panel exit code $RC (124 = hit the time box)"
python scripts/panel_report.py /scratch/gpfs/KOROLOVA/bt4811/steering_agents_thicket/experiments/healthcare_ac_greedy_debate_anon_20261220_231441/panel > /scratch/gpfs/KOROLOVA/bt4811/steering_agents_thicket/experiments/healthcare_ac_greedy_debate_anon_20261220_231441/panel/report.log 2>&1 || echo 'panel_report failed'
exit $RC
