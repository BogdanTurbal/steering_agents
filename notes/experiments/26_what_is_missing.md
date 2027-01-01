# 26. Is anything missing from the formula?

**Date:** 2026-12-31. **Status:** done. **Cost:** free, saved data. **Script:** `experiments/pull23_20261231/missing.py`.

## Question
Once the hidden pull is in the formula, does anything else about the debate help predict the next answer?

## Method
Qwen3.8, 21 set-ups, 4,442 split debates. The formula (own answer, peers' votes, popularity, right answer, question pull, round pull) was fitted on half of the questions. Then 17 extra terms were added **one at a time** and scored on the other half (14,087 answers).

## Results
Error of the formula: 0.4493.

| Extra term | Gain on unseen questions |
|---|---|
| Votes gained last round | +0.0013 [-0.0001, 0.0027] |
| Popularity, extra weight from round 3 | **+0.0010 [0.0005, 0.0017]** |
| Own answer, extra weight from round 3 | +0.0005 [0.0000, 0.0010] |
| Votes in the first round | +0.0004 [0.0000, 0.0008] |
| Extra effect of 2 or 3 peers agreeing | 0.0000 |
| Own first answer | 0.0000 |
| How long the agent has held its answer | 0.0000 |
| Answer the agent just left | +0.0001 |
| What the first or last agent says | 0.0000 |
| The other 6 terms | -0.0004 to +0.0002 |

**The largest gain is 0.3% of the error.** Each peer's vote counts the same, and agents show no memory beyond the current round except through the pull. The momentum term almost disappears: the pull explains it.

**PySR was not run on this:** it would combine the same inputs, and none of them helps much alone. Combinations of terms were not tested.

## Limits
- Terms were tested one at a time. One term out of 17 has an interval clearly above 0, which chance alone could nearly produce.
- One model, one topic. The size of the pull was assumed equal for all questions.
