# 32. How much does debate really gain on ordinary questions?

**Date:** 2026-12-31. **Status:** done. **Cost:** $0.344 (approved up to $0.60). **Folder:** `experiments/family26_20261231/` (`remote.py`, `rq2.sh`, `gemma_medqa2.jsonl`).

## Why
Experiment 30 found that debate adds 19 points over the vote on ordinary medical questions where the first answers differ. That came from only 43 debates (range 7 to 31 points).

## Plan (fixed before results)
Gemma 4 26B answers the other 973 questions of the MedQA test set, 4 answers each, all from OpenRouter. Every split question gets a debate (up to 5 rounds, stops when all agree). Same prompts and settings as experiment 30.

The new questions are analysed **alone first**, as an independent check, and only then together with the first 300.
1. **Gain of debate over the vote on splits.** Confirmed if the range on the new questions is fully above zero. "Large" if the gain is at least 10 points.
2. **Push to the right answer:** clearly stronger than on our benchmark if the range of the difference is above zero.
3. **When all 4 agree:** share right (93% before).
4. **Lone right agent against three:** how often it wins (45% before, 11 cases), and how often a right majority loses.
5. **Over all questions:** gain of the rule "accept if all agree, debate if not".

Debates that break off because of a bad reply are left out, and their number is reported, with a check that counts them by their last complete round.

**Known weaknesses:** one model, 4 options, and the model may have seen MedQA in training.

## Results
Script: `gain32.py`. 972 of 973 questions got 4 answers. One debate broke off; counting it changes nothing.

| | New questions only | New + first 300 |
|---|---|---|
| One answer right | 0.902 | 0.893 |
| Vote minus one answer | +0.013 [0.008, 0.019] | +0.012 [0.007, 0.016] |
| All 4 agree: right | 0.956 [0.942, 0.969] | 0.950 [0.937, 0.962] |
| Splits debated | 131 | 174 |
| Vote -> debate on splits | 0.664 -> 0.733 | 0.626 -> 0.724 |
| **Gain of debate on splits** | **+0.069 [0.000, 0.137]** | **+0.098 [0.040, 0.158]** |
| Gain over all questions | +0.009 [0.000, 0.019] | +0.013 [0.005, 0.022] |
| Lone right agent wins | 0.41 of 17 | 0.43 of 28 |
| Right majority of 3 loses | 0.04 of 68 | 0.04 of 82 |
| Push, minus our benchmark | +0.31 [-0.79, 1.59] | +0.51 [-0.19, 1.59] |

**By the plan:**
1. **Not confirmed on the new questions alone:** the range touches zero. Not "large" either (7 points, not 10). The first 19 points were mostly luck of a small sample. Together: about 10 points, but this includes the sample that raised the question.
2. A stronger push on ordinary questions: still unclear.
3. "Agreed means right" holds: 95-96%.
4. A lone right agent wins about 4 in 10 times, a lone wrong one about 4 in 100.
5. "Accept if all agree, debate if not" gives about 1 point over all questions.

**Limits:** one model, 4 options, possible training exposure.
