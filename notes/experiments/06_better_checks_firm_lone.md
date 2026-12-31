# 06. Better checks when the lone agent holds firm

**Date:** 2026-12-30. **Status:** done. **Cost:** $0.135. **Cap:** $0.15 (standing limit per experiment). **Code:** `scripts/openrouter/checks06.py`. **Data:** `experiments/checks06_20261230/`.

## Why
Experiment 05: when the lone agent of a 3-1 split holds firm in a private re-check, it and the majority are right about equally often. A better check could decide these cases.

## Plan (fixed before the run)
- Saved 3-1 splits (experiments 03 and 05) where the lone agent held firm and one of the two answers is right. Splits where neither is right cannot separate the checks, so we do not pay for them. This uses the answer key to choose questions, so results here are not protocol accuracy.
- Same Qwen4 settings. Each check is asked twice per question, once in each order.
- **Rule-out:** first name the case finding that argues most against each answer, then choose.
- **With arguments:** plain comparison plus one round-0 argument for each answer, votes still hidden.
- **Baseline:** the 8 plain blind comparisons already saved for the same questions.
- **Measure:** how often a single call picks the right answer, compared on the same questions. Unreadable replies count as half.
- Exploratory. With two checks and about 130 questions the interval is about 7 points each way, so only a large gain will show. A check moves on if it beats plain by 5 points or more, and then needs a fresh test, which costs more than $0.15 and needs approval.

## Results
131 questions (42 old, 89 fresh), 524 calls, all readable. The lone agent was right on 73, the majority on 58.

| Check | One call is right | Minus plain [95% CI] | When lone right | When majority right |
|---|---|---|---|---|
| Plain comparison (saved) | 57.7% | | 49.8% | 67.6% |
| Rule-out | 54.6% | -3.1 points [-9.0, +2.7] | 46.6% | 64.7% |
| With arguments | 59.9% | +2.2 points [-5.6, +10.2] | 62.3% | 56.9% |

For scale: always siding with the lone agent scores 55.7% on these questions, always with the majority 44.3%.

- **Neither check passes the 5-point bar.** Rule-out also cost over twice as much as "with arguments" ($0.095 against $0.040), because the agent thinks longer.
- "With arguments" helps the lone agent and hurts the majority by similar amounts, so it mostly shifts who wins. Its gain is not consistent: -8.6 points on old questions, +7.4 on fresh ones.
- All three are only slightly better than always siding with the firm lone agent. Changing Qwen4's prompt has not made it recognise the answer here. Next: a different model as the checker ([07](07_other_model_checker.md)).
