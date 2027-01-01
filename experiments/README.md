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

## Second part: experiments 17-41
31 December 2026 - 1 January 2027. Other models join: Gemma 4 26B and DeepSeek V4.1 Flash, and ordinary questions from the MedQA test set (`family26_20261231/medqa.jsonl`).

| Note | Folder | Contents |
|---|---|---|
| 17 | `mlp17_20261231` | Neural network on reasoning texts. The vectors (`emb.npz`, 21 MB) are left out; `embed.py` rebuilds them |
| 18, 22 | `laws18_20261231` | Models of the whole debate. `all.json`: every debate and first answer in compact form |
| 19 | `ideas19_20261231` | Ideas from outside agents and their tests |
| 20 | `review20_20261231` | Outside review with its own check scripts |
| 21 | `momentum21_20261231` | Why growing answers keep growing: new replies and analysis |
| 23-28 | `pull23_20261231` | The current formula (`pm.py`) and its tests |
| 29-33 | `family26_20261231` | Gemma on MedXpertQA and MedQA, formula comparisons |
| 34-39 | `beyond34_20261231` | Attempts to beat debate, DeepSeek as referee (`paid_ref2.jsonl`), Qwen4 thinking longer (`paid_think39.jsonl`) |
| 40 | `dist40_20270101` | The same question asked 30 times: answers and charts. `sample40.py` costs money |
| 41 | `tempt41_20270101` | What tempting wrong options have in common. `feat.json` holds the option features; `feat41.py` rebuilds them and needs the textbooks |

- Run these scripts from inside their own folder.
- Scripts that read the Qwen3.8 runs expect the branch `healthcare-followup-20261230` in `../followup` next to the repository, or its path in `BF`.
- `look_items.json` has no textbook passages (copyright). To rebuild them, put the files of `MedRAG/textbooks` from Hugging Face into `beyond34_20261231/books/`.
- In these files `key` holds the stage, question and agent, and `cost` is in dollars. In the DeepSeek files, `ref` means referee and `solo` means alone.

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
