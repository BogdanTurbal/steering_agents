# 10. Running the firmness formula through a whole debate

**Date:** 2026-12-31. **Status:** done. **Cost:** none. **Script:** `experiments/pysr09_20261230/simulate.py`.

## Setup
Each agent's next answer is drawn from score(o) = 1.39 x firm supporters of o, for five rounds, then the panel votes (4,000 simulations per question). 1.39 comes from round 1 of the old data. No right answers are used.

We only measured firmness at the start, so a rule is needed for agents that switch. Four rules were compared on the 92 old 3-1 splits and the best one scored on the 194 fresh ones. "Switchers waver" and "switchers firm" tied on the old data (0.0858); the script took the first by a hair.

"V6-style" here means own answer plus number of peers, refitted on the old Qwen4 debates (round 1 and rounds 2-5 separately), without own knowledge or tau.

## Results, fresh 3-1 splits

| | Majority wins | Squared error | AUC (0.5 is chance) | Panel right | Unanimous at end |
|---|---|---|---|---|---|
| Real debates | 90.2% | | | 37.6% | 99% |
| Firmness, switchers waver (chosen) | 95.3% | 0.078 | 0.74 | 37.0% | 82% |
| Firmness, switchers firm | 94.7% | 0.081 | 0.77 | 37.9% | 97% |
| V6-style | 97.2% | 0.093 | 0.54 | 34.9% | 97% |
| Constant (rate from old data) | | 0.090 | 0.50 | | |

- Gain of the chosen rule: over V6-style +0.015 [+0.000, +0.031], over the constant +0.012 [-0.000, +0.024]. Both borderline.
- Switching by round, real: 27, 6, 3, 1, 1%. Switchers firm: 29, 8, 4, 2, 2%. Switchers waver: 29, 9, 7, 8, 9%, which is too restless and explains its low unanimity. "Switchers firm" is the more realistic rule.
- All versions underpredict how often the majority loses.

## Debate's gain without tau
The formula never sees the right answer, yet it predicts a gain over the vote, because right agents are firm more often.

| 3-1 splits | Vote | Predicted by the firmness formula | Real debate |
|---|---|---|---|
| Fresh (194) | 35.1% | 37.0% (+2.0 [+0.7, +3.4]) | 37.6% (+2.6 [-1.0, +6.7]) |
| Old (92) | 34.8% | 36.5% | 41.3% |

So unequal firmness can create a gain that V6 attributes to tau. It covers most of the gain on fresh splits but only about a quarter on old ones, and the real gain is itself uncertain. Tau stays positive in the round-1 fits.

## Usefulness
Good for explaining debates and for screening protocol ideas in simulation before paying. Not a way to pick right answers. Skipping debates it calls safe would not save money, because the private re-check costs about as much as a debate stopped at agreement.

## What-if simulations
`experiments/pysr09_20261230/whatif.py`: all 286 saved 3-1 splits, rule "switchers firm". Vote 35.0%, real debate 38.8%, simulated debate 37.7%.

| Change | Simulated accuracy | Change in points [95% CI] |
|---|---|---|
| One round instead of five | 36.8% | -0.9 [-1.6, -0.3] |
| Each agent sees one random peer | 36.1% | -1.6 [-4.3, +1.1] |
| Each answer shown once, counts hidden | 36.3% | -1.4 [-3.9, +1.1] |
| Lone answer counts double in round 1 | 39.4% | +1.7 [+0.2, +3.2] |
| Lone answer counts triple in round 1 | 40.2% | +2.5 [-1.6, +6.5] |
| 25% / 50% / 75% of firm wrong agents waver | 43.4 / 50.4 / 57.5% | +5.6 / +12.6 / +19.8 |

The last row uses the answer key to choose who wavers, so it is a target and not a protocol. The ranking has not been checked against real protocol runs.
