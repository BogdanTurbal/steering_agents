# 16. Does the cheap rule work on another model?

**Date:** 2026-12-31. **Status:** done, **not confirmed**. **Cost:** none (saved cluster debates). **Script:** `experiments/othermodel16_20261231/check.py`.

## Plan (fixed before scoring)
- The frozen rule of experiment 14, with nothing refitted, on the saved Qwen3.8-27B debates: four anonymous agents, one answer each, 100 test questions.
- **Main:** all such debates pooled, bootstrap over questions (the same question appears in several debates). **Also:** the plain debate run alone, which has unchanged agents; some other runs use agents with slightly changed weights or prompts.
- Same two tests: above the first vote (interval above 0), and not much worse than debate (lower end above -3 points).

## Results
427 splits from 8 debates (73 questions).

| | First vote | One round, then vote | Cheap rule | Debate |
|---|---|---|---|---|
| All 8 debates, 427 splits | 28.0% | 35.1% | 34.0% | 36.8% |
| Two debates with unchanged agents, 92 splits | 25.8% | 33.2% | 30.4% | 35.9% |

- Rule minus first vote: +6.0 points [-0.5, +12.5]. Narrow miss.
- Rule minus debate: -2.8 [-5.7, +0.2]. The lower end is below -3: miss.
- Rule minus one-round vote: -1.1 [-4.6, +2.1]. **Surprise adds nothing here.**
- Expected votes from Qwen3.8's own coefficients give the same 34.0%.
- What does carry over: one round gives most of debate's gain (7.1 of 8.8 points).
- Six of the eight runs use agents with changed weights or prompts. In one run a judge gave the panel's official answer; we used the agents' final vote.
- A first scoring dropped one run by mistake (its judge was counted as a fifth agent). Including it, as planned, made the rule look slightly worse.
