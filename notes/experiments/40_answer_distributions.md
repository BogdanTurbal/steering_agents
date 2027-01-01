# 40. Do easy and hard questions have different answer distributions?

**Date:** 2027-01-01. **Status:** done. **Cost:** $0.139 (limit $0.15). **Folder:** `experiments/dist40_20270101/`.

**Question (Demian):** ask the same question many times and plot how the answers spread. Is there a pattern for easy and hard questions?

## Plan, written before the results
Difficulty is always judged by other models than the one plotted. Otherwise "easy" would be one tall bar by definition.
1. **Free:** 300 MedXpertQA questions with 20 or 40 separate Qwen3.8 answers each. Difficulty: how many of 4 Qwen4 answers are right (4 = easy, 0 = hard).
2. **Paid:** Gemma 4 26B, 30 separate answers on 60 questions: 20 random ordinary ones (MedQA), 20 easy and 20 hard ones of MedXpertQA (both Qwens right, both wrong).
3. **The useful test:** can the shape, without the answer key, tell whether the most common answer is right? First with the share of the top answer alone, then with the rest of the shape added (share of the second answer, spread, number of different answers). Scored on unseen questions.
4. When the top answer is wrong: is the right one second, rare, or never given?

## Results
Charts: `distributions_gemma.png`, `sure_vs_right_qwen38.png` in the experiment folder.

**Gemma, 30 answers per question, 20 questions per group:**

| | Ordinary (random) | Benchmark, easy | Benchmark, hard |
|---|---|---|---|
| Share of the top answer | 0.96 [0.90, 1.00] | 0.89 [0.81, 0.95] | 0.79 [0.69, 0.87] |
| One answer gets at least 90% | 17 of 20 | 14 of 20 | 9 of 20 |
| ... and that answer is right | 17 of 17 | 13 of 14 | **2 of 9** |
| Spread (bits) | 0.12 | 0.34 | 0.80 |

**Qwen3.8, 300 benchmark questions.** Difficulty by 4 Qwen4 answers, known for 182 of them:

| Right Qwen4 answers | n | Top share | One answer at least 90% | Top answer right |
|---|---|---|---|---|
| 4 of 4 | 57 | 0.92 | 0.75 | 0.82 |
| 1-3 of 4 | 37 | 0.64-0.74 | 0.18-0.45 | 0.40-0.64 |
| 0 of 4 | 88 | 0.77 | 0.42 | 0.07 |

1. **There is a pattern.** Easy questions give one tall bar. Hard ones are more spread on average, but they come in two kinds: spread over several answers, or one tall bar on a wrong answer.
2. **The middle is the most spread,** not the hardest questions.
3. **The shape hardly tells if the top answer is right** on the benchmark. Agreement under 50%: right 23%; 100%: right 55% [45, 66]. Top share alone: AUC 0.56 (0.5 = coin). Adding the second answer, the spread and the number of answers: AUC 0.57, error +0.0054 better [-0.0087, 0.0186], unclear.
4. **More samples do not find the right answer.** When the top answer is wrong (178 questions), the right one is second in 28%, lower in 17% and never given in 55%. When the model is sure and wrong (73 questions), it is never given in 79%.

**Meaning:** a spread answer is a warning sign. A tall bar is not proof, at least on this benchmark. This is the same limit as in note 27, seen from single answers.

**Limits:** 20 questions per group for Gemma. Easy and hard are extremes: both Qwens right or both wrong, the middle left out. Being wrong together may also mean a wrong answer key. MedQA has 4 options, MedXpertQA 10. The benchmark was filtered to keep questions AI gets wrong, which adds tall wrong bars.

## Distribution over the options (free, `options40.py`)
What was asked for first: how the answers spread over A, B, C... Charts: `options_per_question.png` (30 questions, Gemma), `options_by_rank.png` (Qwen3.8).

| Qwen3.8, average share | 1st answer | 2nd | 3rd | 4th |
|---|---|---|---|---|
| Easy (4 of 4 Qwen4 right), 57 | 92% | 6% | 1% | 0% |
| Middle (1-3 right), 37 | 69% | 20% | 7% | 3% |
| Hard (none right), 88 | 77% | 16% | 5% | 2% |

- Even on hard questions answers go to 2-4 of the 10 options, never evenly over all. The model drops most options and is drawn to a few.
- **Same shape, right or wrong.** On 157 questions where the top answer has under 90%: 62 / 26 / 8% when it is right (52), 62 / 24 / 8% when it is wrong (105).
- No strong preference for a letter: every letter gets 8-12% of the answers, and 7-14% of the right ones.
