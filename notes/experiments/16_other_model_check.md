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

## Second check, plan (written before scoring)
Bohdan's branch `healthcare-followup-20261230` has per-round votes for 200 other questions, two debates each. Same frozen rule and same two pass marks.
- **Main:** every plain Vanilla Debate with unchanged agents and one first answer each, pooled, bootstrap over questions.
- **Also:** all other runs there with the same debate protocol.

## Second check, results (`check200.py`)
| Qwen3.8, disagreements only | First vote | One round, then vote | Cheap rule | Debate |
|---|---|---|---|---|
| **Plain debate, 2 runs, 362 splits, 127 questions (main)** | 28.4% | 32.3% | 31.8% | 32.0% |
| 19 other debate runs, 4,080 splits, 200 questions | 27.1% | 34.5% | 34.9% | 35.5% |

Main test, in points:
- Rule minus first vote: +3.4 [-1.1, +7.9]. Miss. Debate itself does not clearly beat the first vote here: +3.7 [-0.7, +8.2].
- Rule minus debate: -0.3 [-3.2, +2.5]. The lower end just misses -3.
- Rule minus one-round vote: -0.5 [-2.6, +1.5]. Surprise adds nothing again.
- **One-round vote minus debate: +0.2 [-2.1, +2.6].** In the 19 other runs: -1.0 [-2.0, -0.1].

**Meaning:** on Qwen3.8, one round and a plain vote is about as good as five rounds. The surprise part looks specific to Qwen4, or was partly luck there. The other runs use changed openings or agents and share questions, so they are supporting evidence only.
