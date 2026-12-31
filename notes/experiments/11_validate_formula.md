# 11. Validating the firmness formula on new questions

**Date:** 2026-12-31. **Status:** done. **Cap:** $1.00 (approved by the user for this run). **Code:** `scripts/openrouter/validate11.py`. **Data:** `experiments/validate11_20261231/`.

## Plan (fixed before the run)
- Up to 500 new questions: none of V6's 100 test questions, our 400, or the 800 of experiment 05. Same Qwen4 settings.
- For **every** split, not just 3-1: one private re-check per agent, and plain debate stopped once all agents agree (at most five rounds). The formula was chosen on all split types but tested only on 3-1.
- All constants frozen from the first data, nothing refitted:
  - Firmness formula: 1.39 x firm supporters.
  - Previous formula: stay 0.91, peers 1.24 / 2.53 / 3.50, own firmness 0.71, moved alone 1.26.
  - V6-style: stay 1.32, peers 1.10 / 2.29 / 3.50.
- **Main test:** log-loss of round-1 choices over all splits, firmness formula against the previous formula. Confirmed if the 95% interval of the gain is above 0 (bootstrap over questions).
- **Also reported:** each split type; predicted against actual keep rates, including the earlier miss (firm lone agent against two firm and one wavering: predicted 20%, seen 50% of 18); the five-round simulation with "switchers firm" (chance the leading answer wins, accuracy).
- Questions left unfinished at the cap are dropped.
- The debates are saved as the baseline for later protocol tests.

## Results
Cost $0.995. 498 questions, 206 splits, **161 complete**. Stopped by hand at the cap, before looking at results, because only one call at a time could still run. The 45 missing splits are probably not random: long debates and long replies finish last, so quick agreement is likely over-represented.

**Main test: narrowly missed.** Held-out error, constants frozen:

| Splits | V6-style | Previous | Firmness (1.39) | Gain over previous [95% CI] |
|---|---|---|---|---|
| All (161) | 0.430 | 0.416 | 0.389 | +0.028 [-0.002, +0.060] |
| 3-1 (96) | 0.191 | 0.187 | 0.178 | +0.009 [-0.026, +0.050] |
| 2-2 (35) | 0.713 | 0.715 | 0.680 | +0.036 [-0.042, +0.111] |
| 2-1-1 (29) | 0.849 | 0.784 | 0.699 | +0.085 [+0.012, +0.154] |

- Over V6-style: +0.042 [+0.000, +0.084].
- **The flip pattern is weaker here.** Majority overturned in 2 of 15 splits when a majority agent wavers (earlier 12 of 25 and 11 of 27) and 1 of 81 when all are firm. Only 3 of 96 majorities were overturned at all, against 10% before, which fits the missing long debates.
- The earlier miss did not repeat: firm lone agent against two firm and one wavering, predicted 20%, seen 12% (8 agents).
- Wavering agents hold on more than the formula says: majority waverers with one firm peer 80% against 50% (10 agents), with two 100% against 82% (9).
- Five-round simulation: predicts 33.8% right on all splits, real 37.9%, vote 32.3%. It explains about a quarter of debate's gain.
- Right agents are firmer: +10 points [+1, +19], 103 questions. Third data set in a row.
- **Debate beats the vote again:** +5.6 points on splits [+1.6, +9.9]; 44.6% against 42.3% over all questions.

**Weighted re-check vote (frozen weights, `pysr12_20261231/recheck_vote.py`): did not hold up.** 34.8% on the new splits, plain re-check vote 35.4%, first vote 32.3%, debate 37.9%. Weighted minus debate: -3.1 points [-8.4, +1.9]. Re-checks cost $0.00082 per split question, debate stopped at agreement $0.00089.
