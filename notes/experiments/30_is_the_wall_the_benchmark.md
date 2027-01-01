# 30. Is the wall about debate, or about this benchmark?

**Date:** 2026-12-31. **Status:** done. **Cost:** $0.133. **Folder:** `experiments/family26_20261231/` (`local.py`, `queue.sh`).

## Why
All debate results so far use MedXpertQA. Its authors filtered the questions with AI models ([paper](https://arxiv.org/pdf/2501.18362), section on data filtering, read in full):
- a question was **removed if any basic AI model answered it correctly 4 times out of 4**;
- a question that all AI models got wrong was **kept**.

This keeps questions where models are confidently wrong. "The model is sure, and right only half of the time" may come from this choice and not from debate.

## Plan (fixed before results)
One model (Gemma 4 26B, local), two sets: 150 of our MedXpertQA questions, and 300 random questions from the MedQA test set, which did not go through this filter. 4 answers each, then debates on splits (up to 5 rounds).
1. **Sure and right:** share right when all 4 answers agree.
2. **Voting:** gain of 4 votes over one answer.
3. **Debate:** gain over the vote on splits, and the formula's push to the right answer compared with the size of the pull.

The wall is **mainly the benchmark** if on MedQA the sure answers are mostly right (over 85%) **and** the push to the right answer is clearly stronger. It is **about debate** if the push is just as weak on MedQA splits.

**Known weaknesses:** MedQA has 4 options, not 10. The model may have seen it in training. Few splits are expected, so point 3 may stay unclear.

## Side check: can the filter alone make a wall? (`filter_sim.py`)
Imaginary questions with a shared pull per answer and a push to the right answer, filtered by the paper's first rule with 5 imaginary basic models. For a new model:

| | Before the filter | After |
|---|---|---|
| Right when sure (over 90% on one answer), example 1 | 0.92 | 0.61 |
| Right when sure, example 2 | 0.98 | 0.79 |

So the filter can cause a large part of "sure but wrong". The numbers depend on assumed settings and are not an estimate for MedXpertQA.

## Change of plan
The user asked to use OpenRouter. The local run was paused after 1,122 of 1,200 MedQA first answers. The rest (missing first answers, all debates) uses the same model, Gemma 4 26B, on OpenRouter, hard stop at $0.15. The local copy is compressed to 4 bits and the OpenRouter one may not be, so the two sources can differ slightly.

## Results
Done, $0.133 on OpenRouter (user asked for it, limit $0.15). Script: `wall2.py`. One model on both sets.

| Gemma 4 26B | MedQA (ordinary), 297 questions | Our benchmark, 149 questions |
|---|---|---|
| One answer right | 0.861 [0.827, 0.894] | 0.352 [0.287, 0.419] |
| **All 4 agree: right** | **0.929 [0.893, 0.960]** | **0.437 [0.324, 0.549]** |
| Gain of 4 votes over one answer | +0.006 [-0.004, 0.017] | +0.010 [-0.013, 0.034] |
| Finished debates on splits | 43 | 78 |
| Vote -> debate, on splits | 0.512 -> 0.698 | 0.295 -> 0.410 |
| **Gain of debate** | **+0.186 [0.070, 0.314]** | **+0.115 [0.038, 0.199]** |
| Same, right answer among the first answers | +0.200 [0.075, 0.325] | +0.178 [0.044, 0.311] |
| Push to the right answer / size of the pull | 2.30 / 2.05 | 1.41 / 1.27 |

Push, ordinary minus ours: +0.88 [-0.16, 2.52], unclear.

**By the plan:** the first condition for "mainly the benchmark" is met (92.9%, over 85%). The second is not: the push is not clearly stronger. So the answer is mixed:
- **"Sure but wrong" is mostly a feature of the benchmark** (or of its difficulty; the two were not separated).
- **Debate does help on splits,** on both sets. For Gemma the gain on our benchmark is larger than for the Qwens (about 5 points).
- **Voting among copies of one model gives almost nothing** on either set.
- Over all MedQA questions the gain of debate over the vote is about 2.7 points, since only 15% are split.

**Limits:** 43 and 78 debates. MedQA may be in the training data and has 4 options, not 10. MedQA first answers are mostly from the local copy, debates from OpenRouter.

## Later
Experiment 32 repeated the MedQA part on 973 more questions: debate gains 7 points on splits there [0, 14], not 19. The 19 and the "2.7 points over all questions" above are too high.
