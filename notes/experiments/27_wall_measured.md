# 27. Everything one model says is worth one debate

**Date:** 2026-12-31. **Status:** done. **Cost:** free, saved data. **Scripts:** `experiments/pull23_20261231/ceiling.py`, `ceiling_check.py`.

## Question
Note 25 predicts a wall: the same model repeats the same pull, so more of its output should not help. Is that true when we use all of it?

## Method
Qwen3.8, 200 questions. For each: 42 debates (21 set-ups, twice), 20 runs of ten other protocols, 32 separate answers. "Learned weights" combines all of it, trained on other questions (10 parts).

## Results
| Answer taken from | Right, all 200 | Right, 83 uncertain questions |
|---|---|---|
| One plain debate | **0.419** | **0.334** |
| 32 separate answers, most common | 0.410 | 0.325 |
| First answers of all set-ups, most common | 0.410 | 0.325 |
| 42 debates, most common winner | 0.410 | 0.337 |
| 20 runs of ten protocols, most common winner | 0.410 | 0.325 |
| All of it, learned weights | 0.410 | 0.325 |

- Learned weights against one debate: -0.009 [-0.039, 0.020]. **A gain above about 2 points is unlikely; for uncertain questions, above about 5.**
- The equal numbers were checked: the methods pick different answers on 9 to 18% of questions, and win as often as they lose.
- **Being sure is not being right.** When one answer wins over 90% of the debates (123 questions), it is right in 50% of cases.
- The right answer was proposed at least once in 90% of questions, so it is usually seen and not chosen.

## What it means
With this model, protocols, repeats and votes have nothing left to give on these questions. What remains: knowledge from outside the model (another model family, search, documents), training, or correcting the answer keys.

## Limits
One model, 200 hard questions. Only the answers were combined, not the text of the reasons (note 17 found nothing useful there for the other model). Some answer keys may be wrong; this would lower every row.

**Important limit, added later:** MedXpertQA was filtered with AI models. Questions that a basic model answered correctly 4 times out of 4 were removed, and questions all models got wrong were kept ([paper](https://arxiv.org/pdf/2501.18362)). So confident wrong answers are over-represented here. The wall may be much weaker on ordinary questions. **Note 30 tested this with another model:** on ordinary questions agreeing answers are right 93% of the time, and debate gains 19 points on splits.
