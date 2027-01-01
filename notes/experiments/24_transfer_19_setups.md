# 24. One formula, 21 debate set-ups

**Date:** 2026-12-31. **Status:** done. **Cost:** free, saved data. **Folder:** `experiments/pull23_20261231/` (`many.py`, `many_pop.py`, `made_of.py`, `runs.py`).

## Question
Does the debate formula (note 23) predict debates that start in very different ways, without refitting?

## Method
- Qwen3.8, 200 questions. The formula was fitted on plain debates for half of the questions and applied unchanged to the other half, then the halves were swapped.
- 21 saved runs: 2 plain ones and 19 where first answers were asked for differently (two guesses, only some options shown, argue for and against, other prompts). 172 to 400 split debates each.
- Second version: adds **popularity**, how often the model gives an answer in 32 separate samples.

## Results
| | Result |
|---|---|
| Set-ups where the pull improves prediction over votes alone | **21 of 21**, every interval above 0 |
| Set-ups where the round part helps further | 20 of 21 |
| Set-ups where popularity helps further | 20 of 21 (13 with intervals above 0) |
| Debates ending unanimous, average of 19 | real 96%, predicted 98% |

| Average over the 19 other set-ups | Real | Without popularity | With popularity |
|---|---|---|---|
| Right after debate | **0.349** | 0.316 | 0.339 |
| Momentum | **0.30** | 0.41 | 0.36 |
| Link with real accuracy across set-ups (correlation) | | -0.25 | +0.37 |

- **Popularity matters most when agents are made to give answers they would not choose freely.** Only a quarter of the options shown: error 0.655 -> 0.526, predicted accuracy 0.249 -> 0.365 (real 0.399).
- Popularity and solo re-checks improve prediction but **do not shrink the hidden pull**: Qwen3.8 1.20 -> 1.22, Qwen4 1.01 -> 1.12. What wins in a debate is not the same as what the model answers alone. The position of the option (A-J) has no effect.

## Where the formula fails
- Too much momentum in most of the other set-ups.
- It cannot rank set-ups by accuracy: +0.37 over 19 points is weak and rests on the two set-ups with hidden options.
- The run with separate greedy prompts per agent fits worst: 91% end unanimous, predicted 99%.
