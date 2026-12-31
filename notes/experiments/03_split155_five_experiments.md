# 03. Five experiments on the 155 split questions

**Started:** 2026-12-30. **Status:** done, except GLM-5.3 and Gemma 4 31B, which their providers blocked; stopped. **Code:** `scripts/openrouter/split155.py`. **Data:** `experiments/split155_20261230/`.

All arms use the 155 of 400 questions where the four Qwen4 agents of experiment 01 disagreed, and the same saved round-0 answers. The 245 unanimous questions keep their answer. Model settings as in experiment 01. One run per arm.

## Plan (written before the results)

| Arm | What happens | Question |
|---|---|---|
| Debate | V6's Vanilla Debate prompt, 5 rounds, judge breaks final ties | Does the other half of the math model hold on Qwen4? |
| Blind judge | Two most-voted answers, chosen without the right answer; 4 judgments per order; no votes or arguments shown | Is the gain from experiment 01 real? Does it beat debate? |
| Solo revision | Same 5 rounds, but no peers. The closing line drops its mention of peers | How much of the gain is just thinking again? |
| Labels only | Debate, but peers' arguments are hidden. Agents still see their own | Do arguments help, or only votes? |
| Free models | Nemotron 3 Ultra, Nemotron 3.5 Super VL, Nemotron 3.5 Lightning, GLM-5.3, Gemma 4 31B; one answer each | Do other models get right what Qwen4 gets wrong? |

**Control for the free models:** four fresh Qwen4 answers per question. A new sample of the same model also fixes some mistakes by luck, so other models must beat that.

**How the results change the plan**
- Blind judge beats debate: it becomes the base of the new protocol.
- Solo matches debate: peers add little; focus on checking.
- Labels-only matches debate: arguments are not being used.
- Other models find right answers that fresh Qwen4 misses: mixed panels become the priority.

**Expected precision:** only differences of about 3 points or more in overall accuracy will show clearly. Any winner needs a confirmation run on fresh questions.

## Results

Paid arms: 11,200 replies, $2.62, all 155 questions finished, 1 unparsable reply. Scripts: `analyze.py` and `analyze_free.py` in the data folder.

### Accuracy over all 400 questions
The 245 unanimous questions (123 right) count for every method. Tied round-0 votes get partial credit, so the round-0 vote is 0.443 here (0.410 if ties count as wrong). Differences are paired, with 95% bootstrap intervals over the split questions.

| Method | Accuracy | Points vs round-0 vote | Points vs debate | Cost after round 0 |
|---|---|---|---|---|
| Round-0 vote | 0.443 | | -2.7 [-4.9, -0.4] | |
| Labels-only debate | 0.475 | +3.2 [+1.2, +5.2] | +0.5 [-1.2, +2.2] | $0.63 |
| Blind judge, 8 votes | 0.471 | +2.7 [+0.1, +5.3] | 0.0 [-2.9, +2.8] | $0.36 |
| Debate | 0.470 | +2.7 [+0.4, +5.0] | | $0.58 |
| Blind judge, 1 vote (average) | 0.470 | +2.7 [+0.5, +4.9] | 0.0 [-2.4, +2.3] | about $0.05 (1/8 of the above) |
| 8 independent votes (4 old + 4 fresh) | 0.458 | +1.5 [-0.2, +3.2] | -1.2 [-3.5, +1.1] | $0.23 |
| Solo revision | 0.455 | +1.2 [-1.6, +3.9] | -1.5 [-4.0, +1.0] | $0.83 |

### Debate by round
Vote accuracy, rounds 0 to 5: 0.443, 0.466, 0.466, 0.473, 0.474, 0.473. About 80% of the gain comes in round 1.

### Recovery and damage

| Method | Recovery (68 headroom questions) | Damage (41 split questions with a right leader) |
|---|---|---|
| Debate | 0.41 | 0.12 |
| Labels-only debate | 0.38 | 0.02 |
| Solo revision | 0.38 | 0.24 |
| Blind judge, 8 votes | 0.44 | 0.15 |

Damage rests on 41 questions: 0.12 against 0.02 is 5 questions against 1.

### Math model: the debate half
Chance that debate ends right, given k right agents in round 0:

| k | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| V6, Qwen3.8 | 0.01 | 0.21 | 0.65 | 0.95 |
| Here, Qwen4 | 0.02 | 0.26 | 0.68 | 0.94 |

Fitted choice model for plain debate. Own knowledge is measured from the 4 fresh answers, which no debate uses:

| Term | V6 round 1 | Qwen4 round 1 | V6 later | Qwen4 later |
|---|---|---|---|---|
| theta, own knowledge | 0.54 | 0.23 [0.01, 0.48] | 0.31 | 0.28 [0.13, 0.51] |
| kappa, persistence | 1.15 | 1.44 [1.15, 1.84] | 0.93 | 1.19 [0.93, 1.56] |
| lambda, 1 peer | 1.59 | 1.71 [1.21, 2.35] | 2.80 | 1.84 [1.24, 3.26] |
| lambda, 2 peers | 2.60 | 2.87 [2.27, 3.74] | 3.90 | 2.79 [2.32, 4.06] |
| lambda, 3 peers | 3.37 | 3.67 [2.80, 4.66] | 6.17 | 4.43 [3.94, 5.19] |
| tau, discernment | 0.60 | 0.46 [0.02, 0.82] | 0.07 | 0.29 [-0.15, 0.80] |

- Holds: strong conformity that grows with the number of peers, and small positive discernment in round 1.
- Not confirmed: the jump in conformity in later rounds is weaker here. Only split questions are included, so this is not a like-for-like comparison.
- Theta is probably underestimated, because 4 answers measure own knowledge roughly.
- With labels only, round-1 discernment is 0.52 [0.24, 0.86], no lower than with arguments. It does not come from the arguments.

### Free models
Accuracy on split questions, against four fresh Qwen4 answers on the same questions:

| Model | Answered | Accuracy | Fresh Qwen4 | Difference |
|---|---|---|---|---|
| Nemotron 3 Ultra | 155 (complete) | 0.400 | 0.340 | +0.060 [-0.019, +0.139] |
| Nemotron 3.5 Super VL | 155 | 0.381 | 0.340 | +0.040 [-0.035, +0.116] |
| Nemotron 3.5 Lightning | 155 | 0.258 | 0.340 | -0.082 [-0.161, -0.005] |
| GLM-5.3 | 1 | | | |
| Gemma 4 31B | 0 | | | |

- On the 46 split questions where no Qwen4 agent was right, Nemotron 3 Ultra was right on 7%, against 3% for fresh Qwen4.
- When Nemotron 3 Ultra was wrong, 73% of the time it gave a wrong answer that Qwen4 had also given.

## What it means
1. **Peers' arguments add nothing measurable.** Hiding them did not hurt (+0.5 points [-1.2, +2.2]). With this prompt, any benefit of arguments is at most about 1.2 points.
2. **One blind comparison scores the same as five rounds of debate,** at roughly a tenth of the cost. The interval still allows about 2.4 points either way.
3. **Experiment 01's gain survives removing the right answer from pair selection:** +2.7 points instead of +3.4.
4. **Thinking again alone is not clearly helpful,** and it was the most damaging to right leaders.
5. **V6's description of debate carries over to a second model,** especially the chance of ending right given k.
6. **The mixed-panel idea looks weaker than hoped.** The one complete model shares most of Qwen4's mistakes.
7. **Hypothesis, not tested:** some questions that both models get wrong in the same way may have a wrong reference answer. That would cap every method.

## Limits
- One run per arm, 155 split questions. Methods within about 2-3 points cannot be ranked.
- The free models use their default sampling and "reasoning on", not matched to Qwen4's low effort.
- Several methods were compared on the same questions, so the best one may be partly lucky.
