# 02. Math model check on Qwen4

**Date:** 2026-12-30. **Cost:** none (reuses experiment 01). **Script:** `experiments/recognition_qwen4_20261230/check_math.py`.

## Question
Do the V6 formulas (`../debate_math.md`), fitted on Qwen3.8-27B, hold for Qwen4-35B-A3B on other questions?

## Results

| Claim | Result | Verdict |
|---|---|---|
| Difficulty is U-shaped (Prop. 1) | Beta(0.19, 0.25). Predicted counts for 0-4 right agents: 169, 40, 32, 37, 122. Actual: 168, 43, 34, 32, 123 | holds |
| Ceiling formula (Prop. 1) | Fitted on 3 agents, predicts 0.577 for 4. Actual 0.580 | holds |
| Headroom formula (Prop. 2) | Predicts 0.159. Actual 0.170 | holds |
| Wrong answers cluster | Two wrong answers match 81% of the time (V6: 71% on Qwen3.8) | holds, more strongly |
| Discernment (tau) above 0 | 0.46 [0.23, 0.68] for a blind judge | supported; own preference measured from only 4 votes |

**Tokens and difficulty** (first 390 questions to finish): the longest quarter of questions splits the panel 76% of the time, the shortest 4% (AUC 0.86). Tokens barely flag unanimous mistakes (AUC 0.57).

**Negative result:** on the same question, right agents used fewer tokens than wrong ones 50% [43, 57] of the time. Token count shows which questions are hard, not which agent to trust.

## Other findings about V6
- V6's 0.9-point prediction error over 19 runs is close to always guessing their average (about 0.97, assuming those are the runs in Tables 12-14). The runs barely differ, so this is weak evidence.
- Treating a panel as a detector that decides when to overturn the vote (d'), after the one-answer opening: plain debate 1.27, blind lab 1.38, evidence board 1.19, the other eight 1.23 or below. Most protocols overturn more often without choosing better. No error bars.

## Not tested
Conformity, copying, recovery and damage need debate data: experiment 03.

## Update, 2026-12-30: strict prediction test on debate
**Script:** `experiments/split155_20261230/predict.py`. The V6 choice model, with its Qwen3.8 coefficients and no refitting, simulates the 155 Qwen4 debates from their round-0 answers. Own knowledge comes from 4 fresh answers per question (V6 used 40).

| Quantity | V6 model predicts | Plain debate | Labels-only debate |
|---|---|---|---|
| Overall accuracy | 46.8% | 47.0% | 47.5% |
| Ends right, 0 right at start | 0.01 | 0.02 | 0.02 |
| Ends right, 1 right at start | 0.19 | 0.26 | 0.23 |
| Ends right, 2 right at start | 0.73 | 0.68 | 0.71 |
| Ends right, 3 right at start | 0.98 | 0.94 | 1.00 |
| Panels unanimous at the end | 0.93 | 0.96 | |
| Agents switching, rounds 1-5 | 43, 27, 15, 8, 5% | 38, 14, 6, 4, 2% | |

- **Good at averages.** Accuracy and the pattern by k are close.
- **Discernment carries the gain.** With tau set to 0 the model predicts 44.7%, almost the round-0 vote (44.3%).
- **Too slow to settle.** Real agents stop switching sooner than predicted.
- **Not better question by question.** On the 109 split questions where someone proposed the right answer, squared error (lower is better) is 0.171 for the full model, 0.162 for simply using V6's table by number of right agents, 0.197 for keeping the round-0 vote. Full model minus table: no clear difference (0.009 worse [-0.029, +0.050]). See the follow-up below: a better estimate of own knowledge does not change this.
- **Labels-only debate behaves like plain debate,** which supports a model that ignores arguments.

**Gap:** tau needs to know the right answer, so the model describes debates but cannot say which answer to trust or why a new protocol would do better.

### Follow-up: is the full model held back by too few answers? No
**Script:** `experiments/split155_20261230/predict_knowledge.py`. Squared error on split debates where someone proposed the right answer; lower is better. The Qwen3.8 rows use seven older 4-agent debates on the 100-question test set, which V6 did not fit its coefficients on.

| Data | Answers used for own knowledge | Count table | Full model | Table minus model [95% CI] |
|---|---|---|---|---|
| Qwen3.8, 239 debates, 61 questions | 4 | 0.220 | 0.209 | +0.011 [-0.033, +0.056] |
| same | 8 | 0.220 | 0.218 | +0.003 [-0.040, +0.048] |
| same | 20 | 0.220 | 0.219 | +0.002 [-0.041, +0.046] |
| Qwen4, 109 debates | 4 | 0.162 | 0.172 | -0.010 [-0.050, +0.028] |
| same | 8 (4 fresh + 4 round-0) | 0.162 | 0.173 | -0.011 [-0.036, +0.013] |

- More answers do not help. We first blamed the 4-answer estimate; that explanation is wrong.
- Plain and labels-only debate, from the same start, end the same way on 87% of the 109 questions. Pure chance would then account for a squared error of about 0.065 at most, against 0.162 for the count table. So something systematic about the questions decides the outcome, and neither model captures it.
