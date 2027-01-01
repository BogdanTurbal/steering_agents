# 25. Who shares the hidden pull, and what that says about the wall

**Date:** 2026-12-31. **Status:** done. **Cost:** free, saved data. **Folder:** `experiments/pull23_20261231/` (`prompts_pull.py`, `models.py`, `limit.py`, `mix.py`).

## 1. The pull is the same under different prompts
Share of the question's pull that two set-ups have in common:

| Compared | Common share |
|---|---|
| Plain debate and its repeat (control) | 1.00 [0.88, 1.00] |
| Plain and six other first-round set-ups | **0.85 to 1.00** (lowest interval 0.69) |
| **Qwen3.8 and Qwen4**, 92 questions | **0.45 [0.11, 0.89]**, unclear |

Controls for the model comparison are noisy: Qwen3.8 against itself 0.84 [0.56, 1.00].

## 2. Why this makes a wall
Simulations with the fitted formula, split questions:

| | Qwen3.8 | Qwen4 |
|---|---|---|
| Real debate | 0.328 | 0.390 |
| Formula | 0.332 | 0.394 |
| Push to the right answer / size of the question's pull | 0.63 / 1.25 | 0.82 / 1.08 |
| If 4 **independent** pulls could be averaged | 0.42 | 0.55 |
| Right answer is among the first answers | 0.586 | 0.650 |

The pull is larger than the push to the right answer. Repeating a debate or changing its rules keeps the same pull, so errors do not cancel. This explains why ten protocols gave about the same accuracy. The "4 independent pulls" row is a calculation, not a measurement. The formula was fitted on these debates, so the match in the first two rows is a check, not a proof.

## 3. Mixing Qwen3.8 and Qwen4 does not help
Majority vote over separate answers, 282 shared questions, unanimous ones included:

| Votes | Right |
|---|---|
| 4 x Qwen3.8 | 0.382 |
| 4 x Qwen4 | **0.419** |
| 2 + 2 | 0.407 |
| 8 x Qwen3.8 | 0.387 |
| 4 + 4 | 0.413 |

2 + 2 against 4 x Qwen4: -0.013 [-0.034, 0.008]. When both models are wrong (50% of questions) they name **the same wrong answer 71%** of the time. They are too alike. Either they learned the same mistakes, or some answer keys are wrong.

**What would break the wall:** a source of errors that differs from Qwen's. A model from another family is the direct test (see `PAID_IDEAS.md`).

**Important limit, added later:** MedXpertQA was filtered with AI models. Questions that a basic model answered correctly 4 times out of 4 were removed, and questions all models got wrong were kept ([paper](https://arxiv.org/pdf/2501.18362)). So confident wrong answers are over-represented here. The wall may be much weaker on ordinary questions. Note 30 tests this.
