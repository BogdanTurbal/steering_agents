E=experiments/family26_20261231; G=lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit; O=mlx-community/gpt-oss-20b-MXFP4-Q8; H=data/demian/healthcare/data.jsonl
.venv/bin/python -u local.py $G gemma_medqa $E/medqa.jsonl $E/medqa_q.json 80
.venv/bin/python -u local.py $G gemma_mx $H $E/mx_q.json 100
.venv/bin/python -u local.py $O oss_mx $H $E/mx_q.json 0
echo ALL DONE
