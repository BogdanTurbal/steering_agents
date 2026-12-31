# 01. Blind recognition test

**Date:** 2026-12-30. **Cost:** $0.52. **Data:** `experiments/recognition_qwen4_20261230/` (`run.py`, `analyze.py`, `records.jsonl`).

## Question
When the right answer is proposed but loses the vote, can a fresh agent recognise it in a fair comparison? If not, better discussion alone is unlikely to rescue it.

## Setup
- Model: [Qwen4-35B-A3B](https://openrouter.ai/qwen/qwen4-35b-a3b) on OpenRouter, provider Wafer (fp8), low effort, temperature 1.0, top-p 0.95, top-k 20.
- 400 MedXpertQA questions, outside the 100-question test set: the 200 "construction" questions already used for tuning in V6, plus 200 others. The others may overlap V6's 200 confirmation questions, whose list was not on GitHub at the time.
- Round 0: 4 independent answers per question.
- Pairs: 109 questions where the agents disagreed and at least one was right. A fresh agent saw only the right answer and the most popular wrong one, with no votes, names or arguments. 4 judgments per order, 8 per pair.

## Results
- Round 0: single-agent accuracy 0.437, vote 0.410 (ties count as wrong), ceiling 0.580. 245 questions unanimous (123 right), 155 split.

| Right answer in round 0 | Pairs | Judge picks it [95% CI] |
|---|---|---|
| Losing | 40 | 50% [41, 60] |
| Tied | 28 | 55% [43, 66] |
| Winning | 41 | 76% [68, 83] |
| All | 109 | 61% [55, 67] |

- The judge picks the first option 52% of the time, so there is little position bias.
- Settling split questions by 8 blind judgments would raise accuracy from 0.445 to 0.479 (+3.4 points [+0.9, +5.9]). Here ties count as half.

## Limits
- The right answer was used to choose each pair, which favours the judge. Experiment 03 removes this.
- Comparing the "losing" group's 50% with its 27% share of votes flatters the judge: that group was selected for having few right votes.

## Meaning
By the rule set beforehand ("clearly above 50% when losing"), this is not a clear pass. Some signal exists, worth a few points at most.
