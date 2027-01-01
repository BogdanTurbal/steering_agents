# 19. New questions from ten outside agents

**Date:** 2026-12-31. **Status:** main ideas tested. **Cost:** no OpenRouter spend; uses the Gemini subscription, tests run on saved data. **Folder:** `experiments/ideas19_20261231/`.

## Setup
Ten Gemini Helium agents got the same brief (`brief.md`: findings, failures, available data), each with a different lens (physics, economics, test theory, linguistics, hostile reviewer...). They worked in empty folders without repo access. Each gave 3 questions with a predicted number and a result that would kill the idea. All replies: `out/`. They are one model, so agreement between them is not independent evidence.

Exploratory: about ten tests on questions seen before.

## Results
Q3 = Qwen3.8, Q4 = Qwen4.

| Question | Asked by | Result | Verdict |
|---|---|---|---|
| Does debate only drift to the model's favourite answer? | 6 | Q3: weight of the right answer in round 1 is 0.52 [0.23, 0.86], and 0.51 [0.21, 0.86] after adding the favourite | **No.** A real, small sense of truth remains |
| Is the favourite of 32 fresh samples as good as debate? | 4 | 30.4% against 32.0% for debate: -1.7 points [-7.9, +4.5] | Unclear, no big difference |
| Is the round-1 gain only tie-breaking? | sceptic | Breaking ties by the favourite: 28.5% against 32.3% (-3.8 points [-7.9, +0.1]). On 3-1 splits, with no ties, round 1 gains +3.7 [-0.3, +7.7], round 5 +4.9 [0.6, 9.5] | **Probably not** |
| Does the hidden pull belong to the question or to one run? | sceptic, physicist | Debate repeated with other first votes ends the same 63.8% [56.9, 70.8]. Model: 59.6% if it belongs to the question, 40.3% if redrawn. The second number was unfairly low: popularity alone gives 54.8%. A direct fit (note 20) puts 81% of the hidden pull in the question | **Mostly the question** |
| Do right answers survive rewording better than popular wrong ones? | 5 | 12 first-round prompts: instability weight -0.25 [-0.55, +0.12]; held-out accuracy -0.5 points [-3.0, +1.5] | Expected direction, no useful gain |
| Do arguments loosen wrong answers more than right ones? | 3 | Q4: extra effect for right holders 0.00 [-0.49, +0.48] (first version +0.12, bug fixed) | Not seen, moderate effects possible |
| Do arguments just shrink every weight? | sceptic | Fits worse than "own answer only": +0.007 [0.001, 0.013] | **No** |
| Do hedged rejections reveal belief? | linguist | Q4: +0.06 [-0.08, +0.20] | Not seen |
| Do wrong majorities drop numbers and negations? | linguist | Q4: +0.12 [-0.17, +0.34] | Not seen, crude word matching |
| Does a planted always-reject reviewer sharpen the others? | psychologist | Extra AUC -0.009 [-0.066, +0.051] | Not seen |

## Two leads found on the way (not predicted, need a fresh test)
1. **Answers that others bother to discuss and still do not pick are less often right:** weight -0.31 [-0.50, -0.11] at equal votes (Q4). Choosing with it: 35.0% against 33.2% for the first vote, +1.9 points [-0.9, +4.6].
2. **In code review, debate between same-job reviewers often blurs good and bad code** (`aucall.py`). AUC = chance that a clean program outscores a flagged one. Labels come from the static analyser, except the second code set, which has known vulnerable and patched versions:

| Panel | AUC round 1 -> 5 | Change |
|---|---|---|
| Same job, neutral | 0.770 -> 0.673 | **-0.096 [-0.173, -0.015]** |
| Same job, planted rejecter | 0.779 -> 0.663 | **-0.116 [-0.193, -0.033]** |
| Same job, second code set | 0.863 -> 0.814 | **-0.049 [-0.080, -0.023]** |
| Same job, taint | 0.769 -> 0.782 | +0.013 [-0.031, +0.047] |
| Different jobs, neutral | 0.815 -> 0.793 | -0.023 [-0.055, +0.010] |
| Different jobs, taint | 0.777 -> 0.775 | -0.002 [-0.051, +0.034] |

The first two use the same 100 programs. Likely cause: scores sink to the lowest value (38% -> 83% of programs in the first row) and stop separating anything. The analyser's labels are not perfect truth.

## Not tested yet
Cycles in blind comparisons, near-duplicate options, bad answer keys, holding out against a majority as a trust signal, answers nobody gave first, gains by question type, order of peers in the prompt.
