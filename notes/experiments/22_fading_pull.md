# 22. The hidden pull is partly redrawn every round

**Date:** 2026-12-31. **Status:** done, exploratory. **Cost:** free, saved data. **Folder:** `experiments/laws18_20261231/` (`pull22.py`, `pull22b.py`, logs in `pull22/`).

**Correction:** more exact fitting in note 23 puts the new part at about 30% of the pull, not half.

## Question
Agents seem to share a hidden pull towards some answers. The model with a constant pull made about twice as much momentum as real debates. How does the pull really act?

## Method
- Next answer ~ softmax(own weight + peers' votes + pull + push to the right answer). The pull is random for each question and answer, and shared by the 4 agents.
- Variants were fitted without any momentum term and scored on held-out questions (5 parts).
- Each fitted model then simulated debates from the real first answers, and momentum was measured in them.
- Data: Qwen4, 694 split debates; Qwen3.8, 454 split debates on 182 questions.

## Results
Gain = lower prediction error per answer than the constant pull, on held-out questions.

| Pull | Gain, Qwen4 | Gain, Qwen3.8 | Momentum, Qwen4 | Momentum, Qwen3.8 |
|---|---|---|---|---|
| **Real debates** | | | **0.48 [0.30, 0.67]** | **0.41 [0.24, 0.60]** |
| Constant (old model) | 0 | 0 | 0.85 | 0.61 |
| Only helps an agent keep its own answer | -0.020 [-0.028, -0.013] | -0.031 [-0.047, -0.016] | 0.42 | 0.23 |
| Fades from round to round | +0.006 [0.002, 0.010] | +0.009 [0.001, 0.017] | 0.58 | 0.39 |
| **Constant part + new part each round** | **+0.006 [0.002, 0.011]** | **+0.013 [0.005, 0.022]** | **0.50** | **0.33** |

- **About half of the pull stays and half is new each round:** the constant part is 50% (Qwen4) and 59% (Qwen3.8) of its variance.
- The new model also reproduces the "first-round votes" effect better: Qwen4 real -0.51, new -0.57, old -0.91; Qwen3.8 real -0.30, new -0.40, old -0.66.
- "Fades" and "constant part + new part" were not compared directly, so I do not claim which is right.
- **An agent's reason does not only defend its own answer:** that version predicts worse for both models.

**False-alarm check:** debates simulated with a constant pull, 2 sets per model. The fading model did not predict better (-0.001 to -0.002) and found almost no fading (memory 0.91 to 0.95; real data 0.59 and 0.63).

## What it means
The question gives a lasting pull, and each round adds a new one that all 4 agents share. The new part may come from the reasons written in that round, which are rewritten every time. This is not tested.

It fits experiment 21 only if the pull needs a written reason in view: with votes only there was no momentum.

## Limits
- The gain in prediction is small (about 2% of the error). The main support is that momentum now has the right size.
- Momentum was not used as a target, but it was measured on the same debates the final models were fitted to.
- Several variants were tried after seeing earlier results. Needs a check on new debates.
- The model does not help to pick the right answer.
