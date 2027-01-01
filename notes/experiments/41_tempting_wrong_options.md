# 41. What do tempting wrong options have in common?

**Date:** 2027-01-01. **Status:** done. **Cost:** free, saved answers and a local text model. **Folder:** `experiments/tempt41_20270101/`.

## Why
On hard questions most answers go to a few wrong options (note 40), often the same one. What makes these options tempting?

## Plan, written before the results
Data: Qwen4, 2,138 MedXpertQA questions, 4 answers each. Repeated with Qwen3.8 (300 questions) and Gemma.
- **Tempting** = a wrong option with at least 2 of 4 answers. **Ignored** = a wrong option nobody chose.
- Features of an option, all from text: closeness in meaning to the right option, to the question, to the other options on average, and to its nearest neighbour; words shared with the question; length; how common its words are in 18 medical textbooks.

1. **Description:** how often does the tempting option score higher than an ignored one of the same question? 0.5 = no link. Seven features are tried, so small effects need care.
2. **Use:** on questions where the agents disagree, do these features (without closeness to the right option, which needs the key) help to pick the right answer among the proposed ones, beyond the votes? Scored on unseen questions. Useful only if the range of the gain is above zero.

## Added after the first results, before the next ones
The tempting option is closer in meaning to the question than the right one, and this helped beyond votes. MedXpertQA was filtered with AI answers, and that alone could plant such a pattern. Checks:
- **A.** Without any model answers: is the right option less close to the question than the average wrong one, on MedXpertQA and on MedQA (ordinary, not filtered)? If only on MedXpertQA, it is a feature of the benchmark.
- **B.** Votes + closeness against real debate on the same Qwen4 splits, all of them.
- **C.** The same weights, unchanged, on Qwen3.8, Gemma and MedQA splits.

## Results
**1. What makes a wrong option tempting** (`an41.py`). How often it scores above an ignored option of the same question, 0.5 = no link:

| Feature | Qwen4, 1,262 questions | Qwen3.8, 155 | Gemma, 99 |
|---|---|---|---|
| Close in meaning to the right option | 0.574 [0.556, 0.591] | 0.518 [0.467, 0.572] | 0.577 [0.515, 0.641] |
| Close to the other options on average | 0.569 [0.551, 0.586] | 0.521 [0.468, 0.574] | 0.593 [0.524, 0.662] |
| Has a close twin among the options | 0.560 [0.542, 0.578] | 0.531 [0.479, 0.580] | 0.611 [0.545, 0.676] |
| Close to the question | 0.545 [0.527, 0.562] | 0.569 [0.514, 0.621] | 0.459 [0.393, 0.522] |
| Words shared, length, common words | 0.50-0.52 | 0.47-0.52 | 0.44-0.51 |

All links are weak. When Qwen4's top answer is wrong, it is the nearest neighbour of the right option in 18% of cases (chance 11%).

**2. Use.** On 592 Qwen4 splits where the right answer was proposed, six features lowered the error beyond votes by 0.028 [0.010, 0.047] and added 5.4 points [1.4, 9.3]. Almost all of it came from one feature: the right option is *less* close to the question than the tempting one (right above tempting: 0.382 [0.355, 0.409]).

**3. Checks** (`check41.py`).
- **A. It is a feature of the benchmark.** Without any model answers, the right option is less close to the question than wrong ones on MedXpertQA (-0.052 [-0.065, -0.039]) and **closer** on MedQA (+0.045 [0.024, 0.065]). Picking the option least close to the question is right 13.6% on MedXpertQA (chance 10%) and 21.4% on MedQA (chance 25%).
- **B. It does not beat debate.** All 714 Qwen4 splits: votes + closeness 0.340, vote 0.332, debate 0.386. Minus debate: -0.046 [-0.081, -0.013]. Added to the result of the debate: +0.009 [-0.012, 0.029].
- **C. It does harm on ordinary questions.** Same weights on Gemma's MedQA splits: -0.071 [-0.136, -0.006] against the vote. On Qwen3.8 and Gemma splits of MedXpertQA: +0.041 [-0.006, 0.091] and +0.026 [-0.051, 0.103], unclear.

## What it means
- Tempting options are slightly more like the right one and like the other options. This is a weak tendency, not a usable signal.
- MedXpertQA seems to keep questions where the option that looks closest to the question is wrong. Likely cause: its filter, which removed questions that basic models answer easily. Extra options added by its authors could also play a part. This was not tested.
- **Any method tuned on MedXpertQA can learn this and then fail elsewhere.** New rules should be checked on ordinary questions too.

**Limits:** closeness comes from one small text model. Seven features tried. The link to the filter is our explanation, not proven.
