# 31. The Qwen formula on another company's model

**Date:** 2026-12-31. **Status:** done, exploratory. **Cost:** free, debates from note 30. **Script:** `experiments/family26_20261231/gemma_law.py`.

## Question
Does the formula fitted on Qwen debates predict debates of Gemma (Google), without refitting?

## Results
Prediction error per answer, lower is better:

| Gemma's debates | Votes only | **Qwen4 formula, unchanged** | Fitted on Gemma, held out |
|---|---|---|---|
| Our benchmark, 78 debates | 0.464 | **0.404** | 0.421 |
| MedQA, 43 debates | 0.497 | **0.377** | 0.362 |

- The pull helps on both sets: +0.060 [0.024, 0.102] and +0.120 [0.050, 0.210]. The Qwen3.8 formula gives about the same.
- **It predicts too few right answers:** 0.36 on our benchmark (real 0.41) and 0.59 on MedQA (real 0.70). How votes move carries over between models. How strongly a model leans to the right answer does not, and must be fitted for each.

## Why debate beats the vote (right answer among the first answers)
| 3 against 1 | Right minority wins | Right majority loses |
|---|---|---|
| Qwen3.8 | 23% of 61 | 7% of 70 |
| Qwen4 | 19% of 137 | 4% of 173 |
| Gemma, our benchmark | 25% of 8 | 8% of 13 |
| Gemma, MedQA | 45% of 11 | 0% of 14 |

**A lone agent wins about 3 to 5 times as often when it is right as a lone agent does when it is wrong.** That is the whole gain of debate for 3-1 splits. Gemma's rows are small.
