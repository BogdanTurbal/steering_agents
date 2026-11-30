#!/bin/bash
# Build the Python environment for steering_agents on the current cluster (run on a LOGIN node: needs internet).
#   bash env/setup_env.sh [cluster]        # cluster = della | deltaai (default: auto-detected, see configs/clusters/)
# Installs Miniforge (if no conda is available) and creates the conda env named in the cluster config (env_name),
# then runs the CPU-only tests. Re-running is safe (existing pieces are kept).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CLUSTER="${1:-$(python3 -c "import sys; sys.path.insert(0, '$ROOT'); from steering_agents.cluster import detect; print(detect())" 2>/dev/null || echo unknown)}"
eval "$(python3 "$ROOT/steering_agents/cluster.py" --cluster "$CLUSTER" --shell)"   # exports CL_* variables from the config
echo "cluster=$CLUSTER env=$CL_ENV_NAME conda_root=$CL_CONDA_ROOT"

if [ -n "$CL_MODULES" ]; then
  type module >/dev/null 2>&1 || source /etc/profile.d/lmod.sh 2>/dev/null || true
  module load $CL_MODULES
fi
[ -n "$CL_CONDA_ROOT" ] || CL_CONDA_ROOT="$(conda info --base)"
if [ -n "${CL_PIP_CACHE:-}" ]; then export PIP_CACHE_DIR="$CL_PIP_CACHE"; mkdir -p "$PIP_CACHE_DIR"; fi
if [ -n "${CL_BUILD_TMP:-}" ]; then export TMPDIR="$CL_BUILD_TMP"; mkdir -p "$TMPDIR"; fi   # login-node /tmp can be full (DeltaAI)
if [ ! -x "$CL_CONDA_ROOT/bin/conda" ]; then
  if [ "$CL_CONDA_INSTALL" = "miniforge" ]; then
    arch="$(uname -m)"
    inst="$(mktemp -d)/miniforge.sh"
    curl -fsSL -o "$inst" "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-${arch}.sh"
    bash "$inst" -b -p "$CL_CONDA_ROOT"
  else
    echo "no conda at $CL_CONDA_ROOT; load it first (e.g. module load anaconda3) or fix conda_root in the config" >&2; exit 1
  fi
fi
source "$CL_CONDA_ROOT/etc/profile.d/conda.sh"
conda env list | awk '{print $1}' | grep -qx "$CL_ENV_NAME" || conda create -y -n "$CL_ENV_NAME" python=3.12
conda activate "$CL_ENV_NAME"
python -m pip install --upgrade pip
python -m pip install --resume-retries 20 --retries 10 -r "$ROOT/env/requirements.txt"
python -m pip freeze > "$ROOT/env/freeze_${CLUSTER}_$(uname -m).txt"
python -c "import torch, vllm, transformers, fla; print('torch', torch.__version__, 'cuda', torch.version.cuda, '| vllm', vllm.__version__, '| transformers', transformers.__version__, '| fla', fla.__version__)"
cd "$ROOT" && python tests/fake_engine_test.py && python tests/confidence_test.py
echo "OK: env $CL_ENV_NAME ready. GPU check: sbatch via  python scripts/launch_mas_pipeline.py --cluster $CLUSTER --gpu-check"
