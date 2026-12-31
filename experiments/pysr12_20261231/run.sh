#!/bin/sh
# usage: run.sh SECONDS SEEDS A|B
S=/private/tmp/claude-501/s/346979475647/scratchpad
export PYTHON_JULIAPKG_PROJECT=$S/pysrenv/julia_env JULIA_DEPOT_PATH=$S/julia_depot PYTHON_JULIACALL_THREADS=5 PYTHON_JULIACALL_HANDLE_SIGNALS=yes
cd "$(dirname "$0")" && exec $S/pysrenv/bin/python search.py "$1" "$2" "$3"
