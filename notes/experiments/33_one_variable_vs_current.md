# 33. The one-variable formula against the current one

**Date:** 2026-12-31. **Status:** done. **Cost:** free, saved data. **Script:** `experiments/family26_20261231/onevar.py`.

## Why
The user asked if the early formula, score = 1.39 x number of firm supporters, is worse than the current one. They had never been compared on the same answers. "Firm" means that the agent kept its answer when it re-checked alone.

## Setup
Qwen4, 528 split questions with both a private re-check and a debate, 2,108 answers after the first debate round. All fitted formulas are scored on questions they were not fitted on. The 1.39 formula was fitted earlier on part of these questions, which favours it slightly. Not planned in advance.

## Results
Error per answer, lower is better.

| Formula | Error | Better than 1.39 by |
|---|---|---|
| Own answer + peers' votes | 0.389 | -0.033 [-0.056, -0.011] |
| **1.39 x firm supporters** (refitted: 1.43, same error) | **0.356** | |
| Votes + hidden pull | 0.341 | +0.015 [-0.002, 0.033] |
| **Current: votes + pull + right answer** | **0.335** | +0.021 [0.004, 0.041] |
| Firm supporters + pull | 0.324 | +0.033 [0.021, 0.045] |
| Votes + firm + pull | 0.318 | +0.038 [0.026, 0.051] |
| Votes + firm + pull + right answer | 0.315 | +0.041 [0.028, 0.055] |

- The current formula is better, by about 6%. The gain comes from the pull. With votes alone it would lose to the 1.39 formula.
- **Firmness adds something the current formula misses:** adding it lowers the error by 0.020 [0.011, 0.028].

**Limits:** one model, first debate round only. Firmness needs one extra call per agent. The right-answer term needs the answer key. The pull is not known in advance: it describes agents moving together, so it helps on the four answers jointly.

## Added: the choice model from Bohdan's report
**Script:** `experiments/family26_20261231/v6cmp.py`. The model: score = theta x log(own knowledge) + kappa x own answer + lambda(number of peers) + tau x right answer. "Own knowledge" is how often the model alone gives an answer. The report used 40 samples per question; we have 4, so its result here may be a little too weak (note 02 found that 8 or 20 samples did not help, for predicting how debates end). The report's numbers were fitted on Qwen3.8.

| Formula | 155 questions, own knowledge from 4 fresh answers | 528 questions, own knowledge from the 4 private re-checks |
|---|---|---|
| Votes only | 0.505 | 0.389 |
| Report's model, its own numbers | 0.497 | 0.348 |
| Report's model, refitted | 0.490 | 0.346 |
| 1.39 x firm supporters | 0.457 | 0.356 |
| **Current** | **0.444** | **0.335** |
| Report's model + pull | 0.445 | 0.320 |
| Current + firm supporters | 0.416 | 0.315 |

- As the report defines it (fresh answers), the current formula is better by 0.053 [0.013, 0.098], and by 0.047 [0.020, 0.076] after refitting.
- With the re-checks as own knowledge (our variant) the report's model gets much closer: current is better by 0.013 [0.001, 0.026], and by 0.011 [-0.003, 0.027] after refitting, unclear.
- 1.39 against the refitted report model: +0.034 [-0.005, 0.073] and -0.010 [-0.021, 0.001]. No clear winner.
- Adding the pull to the report's model brings it level with or past the current one. The pull was the missing part.
