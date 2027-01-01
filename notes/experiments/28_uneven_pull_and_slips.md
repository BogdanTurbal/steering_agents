# 28. Fixing late rounds: uneven pull (no) and slips (yes)

**Date:** 2026-12-31. **Status:** done, exploratory. **Cost:** free, saved data. **Scripts:** `experiments/pull23_20261231/uneven.py`, `slips.py`.

## Question
The formula predicts too few changes in rounds 3-5, and too much momentum in some data. Why?

## Tried and rejected
Gain on held-out questions, Qwen3.8 / Qwen4:

| Idea | Gain |
|---|---|
| The question's pull is stronger on some questions | -0.0007 / +0.0004 [-0.0004, 0.0012] |
| The round pull fades over rounds | -0.0001 / +0.0001 |
| The round pull is uneven | -0.0003 / -0.0006 |

## What helped: slips
The formula never let an agent leave a unanimous vote or name an answer that nobody holds. Real agents rarely do:

| Per agent and round | Qwen3.8 | Qwen4 |
|---|---|---|
| Leaves a unanimous vote | **0.16%** (14,676 cases) | **0.16%** (4,988 cases) |
| Names an answer nobody holds, votes split | 0.8% | 0.5% |

With slips at these measured rates (not tuned):

| | Real | Formula | With slips |
|---|---|---|---|
| Qwen3.8, answers changed in the last round | 3.3% | 1.5% | 2.0% |
| Qwen3.8, momentum | 0.42 [0.32, 0.53] | 0.43 | 0.37 |
| Qwen4, answers changed in the last round | 2.0% | 0.7% | 1.0% |
| Qwen4, momentum | 0.44 [0.31, 0.78] | 0.63 | 0.52 |

Late changes improve but are still too few. Momentum fits real debates in both models. **A unanimous vote is practically final:** all four agents stay with 99.4% probability per round.
