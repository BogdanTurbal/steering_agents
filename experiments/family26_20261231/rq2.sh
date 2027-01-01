cd "$(dirname "$0")"
BUDGET=.60 uv run --offline --with httpx --with pyyaml --with numpy python3 -u remote.py google/gemma-4-26b-a4b-it gemma_medqa2 experiments/family26_20261231/medqa.jsonl experiments/family26_20261231/medqa_q2.json 1000 2>&1 | tee medqa2.log
echo ALL DONE | tee -a medqa2.log
