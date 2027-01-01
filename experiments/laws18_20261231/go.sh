#!/bin/sh
# go.sh SECONDS SEEDS PART...   one search at a time, on the quiet efficiency cores
cd "$(dirname "$0")"; . ../../.venv-pysr/env.sh; export PYTHON_JULIACALL_THREADS=4; S=$1; N=$2; shift 2
for p in "$@"; do taskpolicy -b python search.py $p $S $N 2>&1 | grep --line-buffered -E 'search [0-9]|Error' | tee -a run_$p.log; done
echo "ALLDONE $*" | tee -a done.log
