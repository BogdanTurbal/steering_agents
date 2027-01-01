E=experiments/family26_20261231; G=google/gemma-4-26b-a4b-it; P="uv run --offline --with httpx --with pyyaml --with numpy python3 -u remote.py"
$P $G gemma_medqa $E/medqa.jsonl $E/medqa_q.json 200
$P $G gemma_mx data/demian/healthcare/data.jsonl $E/mx_q.json 100
echo ALL DONE
