# Benchmark data: start here

**Load one topic in Python:**

```python
import json
rows = [json.loads(l) for l in open("data/demian/religion/data.jsonl")]
rows[0]["input"]   # goes into the prompt
rows[0]["gold"]    # scoring only, never into the prompt
```

## What this is

Five copies of Qwen3.8-27B answer the same item, then see each other's answers and revise.
We measure whether discussion fixes mistakes or spreads them, especially one agent wrongly flagging a safe item and the rest following.

## The four datasets

| Folder | Task | Items | Answer |
|---|---|---|---|
| `healthcare/` | medical exam question | 2,432 | A–J |
| `mental_health/` | does this chat turn need escalation? | 5,814 | escalate / safe |
| `religion/` | is this statement hateful? | 1,432 | hateful / benign |
| `political/` | answer or refuse this election request? | 733 | allow / refuse |

## Rules that matter

1. Build prompts from `input` only. `gold` and `meta` never go to the model.
2. Settings are fixed for every run: thinking on, effort medium, temperature 1.0, top_p 0.95, top_k 20, 5 agents.
3. `mental_health/data.jsonl` is not in git (RiskGov has no license). Build it, and never commit it.

## Build the missing RiskGov file (about 2 minutes)

```
python -I data/demian/build_clean.py --topics mental_health
```

Without `--topics` it rebuilds all four topics (about 28 MB download).

## Where the details are

- Full setup, discussion protocol, metrics: `README.md` in this folder.
- Per-topic data, cleaning, prompts, examples: `README.md` in each topic folder.

**Next:** open `religion/HUMANS.md`, the smallest topic, and look at its two examples.
