# 05. Fresh test: blind comparison for the lone dissenter

**Date:** 2026-12-30. **Status:** done. **Cost:** $1.64. **Code:** `scripts/openrouter/confirm31.py`. **Data:** `experiments/confirm31_20261230/`.

## Why
On experiment 03's data, every rule that mixed votes, debate, re-checks and blind comparisons scored 45.6-47.8%. The one pattern that stood out was by type of split. On 3-1 splits (92 questions) the right answer won 35% of votes, 41% of debates and 51% of blind comparisons (ties split). On 2-2 splits (34 questions) debate was better: 53% against 34%.

This fits the debate model: a lone right agent rarely holds out against three peers, and a blind comparison removes that pressure. But it was found by looking at the data, so it needs a fresh test.

## Plan (fixed before the run)
- 800 new questions: not in V6's 100 test questions or our earlier 400. Same Qwen4 settings.
- **Rule:** on a 3-1 split, a fresh agent compares the majority's answer with the lone agent's answer, 8 times (4 per order), without votes or arguments. Overturn the majority only if at least 5 of 8 side with the lone agent.
- **Main test:** the rule against plain 5-round debate, on 3-1 splits only. On all other splits the proposed protocol simply uses debate, so nothing differs there.
- **Success:** the 95% interval of the paired difference is above 0.
- **Second test, the firmness finding of experiment 04:** agents that waver alone in a private re-check should drop their answer more often in debate round 1. Model coefficients are frozen from the old data. Success: lower prediction error than the model without firmness, with the interval above 0.
- On the old data the exact rule scored 47.8% against debate's 41.3%: +6.5 points [-2.2, +15.2]. With about 184 splits the interval will be about 6-7 points wide on each side, so an effect of this size has only about an even chance of being confirmed.
- Questions left incomplete by the spending cap are dropped.

## Results
800 questions, single-agent accuracy 0.416. 196 were 3-1 splits; 194 finished and 2 were dropped at the spending cap.

**Main test: not confirmed.**

| On 194 fresh 3-1 splits | Accuracy |
|---|---|
| Vote (majority) | 35.1% |
| Debate, 5 rounds | 37.6% |
| Blind comparison rule | 39.2% |

- Rule minus debate: +1.5 points [-4.6, +7.7] (20 questions better, 17 worse). The old data showed +6.5.
- Rule minus vote: +4.1 [-2.1, +10.3]. Debate minus vote: +2.6 [-1.0, +6.7].

| | Rescues the lone right agent (56) | Loses a right majority (68) |
|---|---|---|
| Debate | 18% | 7% |
| Blind comparison rule | 39% | 21% |

The rule overturns the majority more often in both directions. It is bolder, not clearly wiser.

**Second test, firmness in the debate model: narrowly missed.** Error 0.237 without firmness, 0.227 with it: gain 0.010 [-0.001, +0.022]. The success rule needed the interval above 0. The direction repeats: lone agents that waver alone keep their answer 2% of the time in debate round 1 (56 agents), those that hold alone 12% (138).

**Firmness as a trust signal: repeats.** This was not one of the two planned tests.
- On the same question, right agents hold alone more often than wrong ones: +20 points [+10, +29], 124 questions. The old data gave +11 [+1, +21].

| Lone agent in a private re-check | Old: lone right / majority right | Fresh: lone right / majority right |
|---|---|---|
| Wavers | 17% / 50% (30 splits) | 16% / 48% (56) |
| Holds | 40% / 27% (62) | 34% / 30% (138) |

- On fresh splits, firmness separates "lone agent right" from "majority right" with AUC 0.69, blind comparison with 0.58 (0.5 is chance). No interval was computed for the gap.
- Rules fitted on the old splits and scored on the fresh ones (`combined.py`) do not beat debate: firmness only +0.5 points [-8.2, +9.3], blind comparison only -2.6, both -2.1.

## Meaning
- Drop "blind comparison instead of debate on 3-1 splits" as a proven improvement. It stays a cheap method that scores about the same as debate.
- When a lone agent wavers, trusting the majority is safe. When it holds, the two sides are close to even, and that is where a better check is needed.
- In 36% of 3-1 splits neither answer was right, so no choice between them can help.

## Next, cheaply
Reuse the 286 saved 3-1 splits (92 + 194). Test new checks only where the lone agent holds firm (200 splits), pick one, then confirm once on fresh questions.
