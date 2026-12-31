# Qwen4 debate experiments: raw data and scripts

Medical questions (MedXpertQA text, 10 options), four copies of Qwen4-35B-A3B through OpenRouter, 30-31 December 2026. Plans, results and limits of each experiment are in `notes/experiments/` (same numbers as below). Questions and the answer key are in `data/demian/healthcare/data.jsonl`.

| Note | Folder | Contents |
|---|---|---|
| 01, 02 | `recognition_qwen4_20261230` | First answers to 400 questions; choices between the right and the most popular wrong answer |
| 03, 04, 08 | `split155_20261230` | The 155 disagreements: debate, labels-only debate, solo re-thinking, pair choices, free models |
| 05 | `confirm31_20261230` | 800 new questions, debates on three-against-one splits |
| 06, 07 | `checks06_20261230`, `checks07_20261230` | Other checks on 131 hard splits |
| 09, 10 | `pysr09_20261230` | Formula search and five-round simulation |
| 11 | `validate11_20261231` | 500 new questions; 45 of 206 splits unfinished when the money ran out |
| 12 | `pysr12_20261231` | Larger formula search |
| 13 | `structures13_20261231` | New formula structures, comparison with debate (reuses earlier replies) |
| 14 | `cheap14_20261231` | 440 new questions, frozen one-round rule against debate |
| 15 | `challenge15_20261231` | One rival answer shown in private; firmness votes |
| 16 | `othermodel16_20261231` | The one-round rule on saved Qwen3.8 debates in `results/deltaai/runs/` |

## Raw replies
One JSON object per line in `records.jsonl` (and in the `split155` files). Main fields: `key` (stage, question id, agent; later rounds also carry round and protocol), `parsed` (chosen `label` and `rationale`), `text` (full reply), `think` (reasoning), `cost` in dollars, `inp` and `out` tokens, `finish`, `provider`. Files ending in `_smoke` are small trial runs.

## Reproduce the main results
From the repository root, no API calls:

    uv run --with numpy python3 experiments/cheap14_20261231/analyze.py      # one-round rule against debate
    uv run --with numpy python3 experiments/challenge15_20261231/analyze.py  # private rival answer
    cd experiments/challenge15_20261231 && uv run --with numpy python3 firmvote.py
    cd experiments/othermodel16_20261231 && uv run --with numpy python3 check.py

The collection scripts are in `scripts/openrouter/`. They cost money and need an OpenRouter key in `~/.config/openrouter.key`.

## Worth checking
- Is the frozen rule in `cheap14` computed without using the right answer, and are its questions really unused before?
- Do ties, unfinished debates and unreadable replies get fair treatment?
- Why does the rule work on Qwen4 but not on Qwen3.8?
