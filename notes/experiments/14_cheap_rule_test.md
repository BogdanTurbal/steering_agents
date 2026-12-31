# 14. Test of the cheap rule: one round plus surprise

**Date:** 2026-12-31. **Status:** done, **both tests passed**. **Cost:** $0.776. **Cap:** $0.90 (approved). **Code:** `scripts/openrouter/cheap14.py`. **Data:** `experiments/cheap14_20261231/`.

## Plan (fixed before the run)
- Up to 440 unused questions (none from experiments 01-11 or V6's 100 test questions). Same Qwen4 settings. Every split gets plain debate, stopped at agreement. No re-checks. No new question starts once $0.70 is spent, so that long debates can finish.
- **Frozen rule:** score(o) = 0.1 x first votes + 0.3 x surprise. Surprise = votes after round 1 minus the expected votes, where each agent's expected choice is a softmax over stay 1.32 and 1 / 2 / 3 peers 1.10 / 2.29 / 3.50. Highest score wins; ties share credit.
- **Test 1:** beats the first vote, 95% interval of the difference above 0.
- **Test 2:** not much worse than debate: lower end of the interval above -3 points. "Better than debate" only if the interval is above 0.
- Also reported: a plain vote after round 1 (the simple alternative at the same cost), split types, cost.

## Results
440 questions, 182 splits, **all complete**, so no long debates were cut off. Weights frozen, nothing refitted.

| Method | Right on 182 splits | Right on all 440 | Cost per split after round 0 |
|---|---|---|---|
| First vote | 32.1% | 43.1% | |
| One round, then vote | 36.0% | 44.7% | 0.113 cents |
| **Cheap rule** | **39.3%** | **46.0%** | **0.113 cents** |
| Debate, stopped at agreement | 38.5% | 45.7% | 0.198 cents |

- **Test 1 passed:** rule minus first vote +7.1 points [+2.6, +12.0].
- **Test 2 passed:** rule minus debate +0.8 [-2.5, +4.1]; the lower end is above -3. It is not shown to be better than debate.
- **Surprise adds something:** rule minus one-round vote +3.3 [+0.3, +6.6], at the same cost.
- **Cost:** 57% of debate after round 0. Where debate needed 2 or more rounds (52 splits) 37% of its cost, and 37.5% right against 34.6% (+2.9 [-8.7, +14.4]).
- Counting round 0 for all questions (about $0.42), the whole pipeline costs about 20% less than with debate.
- By type, rule / debate: 3-1 45.5 / 44.5%, 2-2 34.0 / 36.0%, 2-1-1 29.5 / 25.0%.
- Only the rule was right on 7 splits, only debate on 6.

First idea of the project to pass a pre-set test on new questions as a protocol. One model, one prompt, four agents, one benchmark.
