# 29. Do models from other families make different mistakes?

**Date:** 2026-12-31. **Status:** first look done, paused. **Cost:** free, models run on Demian's Mac. **Folder:** `experiments/family26_20261231/` (`ask.py`, `compare.py`).

## Question
The wall (notes 25, 27) stands because one model repeats its own mistakes, and the two Qwens share them. Does a model from another family make different mistakes, and does adding it to the vote give more right answers?

## Plan (fixed before any full result; 8 trial answers were seen while setting up the prompt)
- **Models:** Gemma 4 26B (Google), then gpt-oss 20B (OpenAI), both compressed to 4 bits. Same prompt as the Qwen runs plus "think in at most 100 words", because without a limit Gemma did not finish.
- **Questions:** the 282 that both Qwens answered, 4 answers per question.
- **Mistakes differ** if, when both are wrong, the two models name the same wrong answer clearly less often than the two Qwens do (71%).
- **Mixing helps** if 2 x Qwen4 + 2 x other beats 4 x Qwen4 and the 95% interval excludes 0.
- Also checked: questions where all families agree on the same "wrong" answer. Those answer keys need a look.

## First look (1 Gemma answer per question, 265 questions)
Two single answers, both wrong, how often the same wrong answer: Qwen4 and Qwen3.8 0.629 [0.572, 0.683]; Qwen4 and Gemma 0.569 [0.495, 0.641]; Qwen4 with itself 0.779. 3 x Qwen4 + 1 x Gemma against 4 x Qwen4: 0.000 [-0.011, 0.012].

Gemma's mistakes are not clearly different, and one vote of it does not help. The planned 2 + 2 vote and gpt-oss were not run; the local queue was stopped when the work moved to OpenRouter.
