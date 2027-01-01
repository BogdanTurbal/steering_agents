# 35. The second-thoughts rule: when to trust a lone agent

**Date:** 2026-12-31. **Status:** done, not confirmed. **Cost:** $0.096. **Folder:** `experiments/beyond34_20261231/` (`waver.py`, `paid34.py recheck2`, `second.py`).

## Where it comes from
Experiment 34. Three agents agree, one stands alone. Each agent re-checks its answer alone, without seeing the others. **If the lone agent keeps its answer and someone from the majority moves to it, take the lone answer. Otherwise debate as usual.**

| Cases where the rule acts | n | Lone answer right | Debate right | Difference |
|---|---|---|---|---|
| Qwen4 (pattern found here) | 50 | 0.52 | 0.34 | +0.180 [0.020, 0.340] |
| Gemma (new model, new re-checks) | 11 | 0.82 | 0.45 | +0.364 [0.091, 0.636] |

Over all splits: +0.018 [0.002, 0.035] for Qwen4, +0.016 [0.004, 0.032] for Gemma. The exact condition "moves to the lone answer" was written after seeing both; the wider one, "someone in the majority does not keep its answer", was in the Gemma analysis script before its data came.

## Plan (fixed before results)
Two fresh private re-checks per agent on every Gemma 3-against-1 split (154 questions). Same first answers, same saved debates.
1. **Main:** the rule applied to each fresh pass, averaged over the two, minus debate, over these splits. Confirmed if the range is above zero.
2. **More chances to act:** the rule acts if it is triggered in any of the three passes. Better than one pass?
3. **Strength:** how often the lone answer is right by number of majority re-checks (0 to 9) that moved to it.

**Known weakness:** new re-checks but the same questions, so this tests if the signal is stable, not if it holds on new questions.

## Results
154 splits, 1,240 fresh re-checks.
1. **Not confirmed.** Fresh passes: +0.006 [-0.006, 0.023] against +0.026 [0.006, 0.052] in the first pass. The rule acted 13 and 5 times.
2. Acting on any of three passes: 17 cases, +0.019 [-0.006, 0.052], no better than one pass (+0.006 [-0.009, 0.022]).
3. **The signal itself is strong:** if no majority re-check moves to the lone answer, the lone agent is right 16% of the time (136 splits). If at least one of 9 does, 14 of 18.

Debate usually reaches the lone answer in those cases on its own, so the rule adds little. The first-pass gain was partly luck. A proper test on new questions would need about 1,300 splits (about $1.40 with Gemma), for a gain of well under 1 point over all questions. Not worth it.
