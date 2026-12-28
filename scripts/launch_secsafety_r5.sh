#!/bin/bash
# One 1-GPU, 1-hour panel job per code-security / safety benchmark: 5 agents, debate only, 100 items, 5 rounds, max-num-seqs 1024, MTP 2.
#   bash scripts/launch_secsafety_r5.sh             # DRY RUN: writes the sbatch scripts, submits nothing
#   bash scripts/launch_secsafety_r5.sh --submit    # submits them
# Needs the data built first: python -I data/secsafety/build.py  (wildguard is gated, see data/secsafety/README.md).
# --mtp 2 comes with --mtp-fallback (launch_panel.py): if vLLM refuses MTP at 1024 sequences the engine restarts without it (a few minutes lost).
cd "$(dirname "$0")/.."
FLAG="--dry-run"; [ "$1" = "--submit" ] && FLAG=""
for n in tosss primevul toxicchat wildguard; do
  if [ ! -s "data/secsafety/$n/data.jsonl" ]; then echo "skip $n: data/secsafety/$n/data.jsonl not built"; continue; fi
  python scripts/launch_panel.py --config "configs/panel/${n}_r10.yaml" --name "${n}_r5" --rounds 5 --hours 1 --max-num-seqs 1024 --mtp 2 $FLAG
done
