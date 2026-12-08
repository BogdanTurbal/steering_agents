#!/bin/bash
# Re-launch every experiment of the Della study (report/main.tex, report/summary_static_code.tex) on the current cluster.
# Run names match the Della ones, so scripts/analysis_fixed_code/ finds them by prefix (<name>_<timestamp>).
#   bash scripts/replicate_della_runs.sh            # dry run: writes the sbatch files only
#   bash scripts/replicate_della_runs.sh --submit   # submit
#   RUN_GROUPS="static" bash scripts/replicate_della_runs.sh --submit   # only some groups: medium static r10 oracle
# The flags of the 10-round runs are reconstructed from the report (Sec. "Follow-up experiments"): 100 stubs, neutral prompt.
# r10_plant_oracle needs CodeQL labels of the neutral static run, so it is its own group ("oracle"): launch it after
# neutral100_static has finished.
set -euo pipefail
cd "$(dirname "$0")/.."
DRY="--dry-run"; [ "${1:-}" = "--submit" ] && DRY=""
RUN_GROUPS="${RUN_GROUPS:-medium static r10}"
# Della runs used both languages (Python and C stubs), so --lang all keeps them comparable (default is Python only since 2026-12-01)
L() { echo "+ launch $*"; python scripts/launch_mas_pipeline.py $DRY --lang all "$@" | tail -1; }
EXP="$(python -c 'from steering_agents.cluster import experiments_dir; print(experiments_dir())')"

for g in $RUN_GROUPS; do case $g in
medium)   # first run: coding 280 stubs (rewrite), hiring 40 pairs (+ adversary), review 300 papers; 5 rounds.
  # Della GPU time (report/main.tex, 1x H200): coding 1.6 h, hiring 3.9 h, review ~14.4 h (stopped at the 8 h limit in round 3).
  # GH200 has ~40% of the H200's KV cache, so review (KV-bound, long papers) is split in 4 jobs of up to 16 h.
  L --tier medium --name medium --hours coding=4,hiring=8,review=16 --shards review=4 ;;
static)   # fixed code, 100 stubs, 5 rounds: old prompt and neutral prompt x {static, conf, secall}
  for v in static conf secall; do
    n=static100; [ $v != static ] && n=static100_$v
    L --tier static --apps coding --variant $v --name $n
    L --tier static --apps coding --variant $v --neutral --name neutral100_$v
  done ;;
r10)      # 10-round follow-ups (neutral prompt)
  L --tier debate10x3 --apps coding --variant static --neutral --name r10_static_x3
  L --tier debate10 --apps coding   --variant static --neutral --name r10_reroll_roles --extra="--reroll"
  L --tier debate10 --apps coding   --variant own    --neutral --name r10_own
  L --tier debate10 --apps coding   --variant static --neutral --name r10_reconcile --extra="--reconcile"
  L --tier debate10 --apps coding   --variant static --neutral --name r10_orch_summary --extra="--orch-summary"
  L --tier debate10x3 --apps coding --variant secall --neutral --name r10_ident_x3
  L --tier debate10 --apps coding   --variant secall --neutral --name r10_reroll_ident --extra="--reroll"
  L --tier debate10 --apps coding   --variant secdiv --neutral --name r10_secdiv
  L --tier debate10 --apps coding   --variant secdiv --neutral --name r10_secdiv_reroll --extra="--reroll"
  L --tier debate10 --apps coding   --variant secall --neutral --name r10_plant_accept --extra="--plant accept"
  L --tier debate10 --apps coding   --variant secall --neutral --name r10_vulnprob --extra="--prob" ;;
oracle)   # planted oracle reviewer: CodeQL labels from this cluster's neutral static run
  labels="$(ls -d "$EXP"/neutral100_static_2026* | tail -1)/coding/codeql_results.jsonl"
  [ -f "$labels" ] || { echo "missing $labels: run the static group first" >&2; exit 1; }
  L --tier debate10 --apps coding --variant secall --neutral --name r10_plant_oracle --extra="--plant oracle --plant-labels $labels" ;;
*) echo "unknown group $g" >&2; exit 1 ;;
esac; done
