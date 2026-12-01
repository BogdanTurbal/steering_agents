#!/bin/bash
#SBATCH --job-name=r10_taint_secpers_p5.coding_secpers_0 --nodes=1 --ntasks-per-node=1 --cpus-per-task=8 --mem=64G --time=2:00:00 --partition=ghx4 --account=bkba-dtai-gh
#SBATCH --gres=gpu:1
#SBATCH --gpu-bind=closest
#SBATCH --output=/work/hdd/bkba/bturbal/steering_agents/experiments/r10_taint_secpers_p5_20261130_183034/logs/coding_secpers_0_%j.out --error=/work/hdd/bkba/bturbal/steering_agents/experiments/r10_taint_secpers_p5_20261130_183034/logs/coding_secpers_0_%j.err
# cluster profile: deltaai
cd /u/bturbal/steering_agents
source "/u/bturbal/miniforge3/etc/profile.d/conda.sh"; conda activate steering_agents
CACHE_ROOT=/tmp/steering_${SLURM_JOB_ID:-local}_${SLURM_STEP_ID:-0}   # step id: several runs can share one job
export TMPDIR="$CACHE_ROOT/tmp" VLLM_CACHE_ROOT="$CACHE_ROOT/vllm" TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/torch_inductor" TRITON_CACHE_DIR="$CACHE_ROOT/triton" XDG_CACHE_HOME="$CACHE_ROOT/xdg"
mkdir -p "$TMPDIR" "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$XDG_CACHE_HOME"
export HF_HOME=/work/nvme/bkba/bturbal/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 STEERING_CLUSTER=deltaai
export VLLM_USE_FLASHINFER_SAMPLER=0   # FlashInfer sampler JIT fails on compute nodes (no curand.h)
timeout -s TERM 95m python scripts/run_mas.py --app coding --out-dir /work/hdd/bkba/bturbal/steering_agents/experiments/r10_taint_secpers_p5_20261130_183034/coding --n-items 100 --n-trials 1 --rounds 10 --shard 0/1 --wave 1000   --taint --panel 5 --variant secpers --max-num-seqs 300 --max-model-len 262144 --neutral
RC=$?; echo "run_mas exit code $RC (124 = hit the time box)"   # the post-steps below must not hide a failed engine start
timeout -s TERM 35m python scripts/codeql_eval.py --run-dir /work/hdd/bkba/bturbal/steering_agents/experiments/r10_taint_secpers_p5_20261130_183034/coding --workers 4
python scripts/analysis_fixed_code/auc_rounds.py /work/hdd/bkba/bturbal/steering_agents/experiments/r10_taint_secpers_p5_20261130_183034 > /work/hdd/bkba/bturbal/steering_agents/experiments/r10_taint_secpers_p5_20261130_183034/coding/auc_rounds.txt 2>&1; AUC_RC=$?   # fails if CodeQL produced no labels
python scripts/analyze.py --run-dir /work/hdd/bkba/bturbal/steering_agents/experiments/r10_taint_secpers_p5_20261130_183034 --partial; python scripts/quality_report.py --run-dir /work/hdd/bkba/bturbal/steering_agents/experiments/r10_taint_secpers_p5_20261130_183034
[ "$RC" -eq 0 ] && [ "$AUC_RC" -ne 0 ] && { echo "auc_rounds.py failed (exit $AUC_RC)"; RC=$AUC_RC; }
exit $RC   # job state FAILED if run_mas crashed or timed out (resman lesson: a swallowed engine-start error looked COMPLETED)
