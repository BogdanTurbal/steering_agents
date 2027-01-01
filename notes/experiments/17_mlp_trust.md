# 17. A small neural network that reads the reasoning

**Date:** 2026-12-31. **Status:** done. **Cost:** none (saved replies, runs on the Mac). **Folder:** `experiments/mlp17_20261231/`.

## Why
Rules built on votes and firmness do not beat debate. Flexible models on the same inputs did not help either. The saved reasoning texts are almost unused. Can a small network find in them who is right? If yes, its output can be distilled into a formula.

## Plan (fixed before any result)
- **Data:** all Qwen4 splits with a finished debate from experiments 03, 05, 11 and 14 (about 690).
- **Text:** each agent's first reasoning and its reasoning in debate round 1, turned into vectors by Qwen3-Embedding-0.6B (frozen). Very long texts are cut to the first 1,500 and last 2,500 characters. The average of the question's agents is subtracted, so the vector shows how an agent differs, not what the question is about.
- **Network:** trust = small MLP(text vector reduced to 32 numbers), added up over the supporters of each answer, plus a linear part with first votes, votes after round 1 and surprise. Strong regularisation, average of 5 seeds.
- **Same inputs without text:** the linear part alone. **Same inputs without the MLP:** linear trust.
- **Test:** 10-fold cross-validation by question. Everything, including the reduction to 32 numbers, is fitted on the training folds only. Settings are chosen inside the training folds.
- **Main pass mark:** the MLP with text is more accurate than the linear votes-only model, 95% interval above 0. **To continue to distillation** it must also not be worse than debate on average.
- **Second version, decided now:** trust is first trained on all first answers of the four data sets (about 8,500, including unanimous questions) to predict whether the agent is right, then used as one input. Test questions are kept out of that training too. With two versions, a narrow pass by only one counts as weak evidence.
- Expected precision: about 3-4 points each way, so only a clear gain will show.

## Results
**Main pass mark: failed. No distillation.** 694 Qwen4 splits, 10-fold.

| Chooser | Right | Minus votes-only model |
|---|---|---|
| Votes only (first, after round 1, surprise) | 39.8% | |
| Linear trust from text | 38.9% | -0.9 [-2.0, +0.2] |
| MLP trust from text | 39.8% | 0.0 (never changed a pick) |
| Trust trained first on all first answers | 39.9% | +0.1 [-0.4, +0.7] |
| Full debate | 38.8% | -1.0 [-2.7, +0.6] |

- In every fold the MLP chose the strongest penalty offered, which switches the text off.
- Pretrained trust ranks the right agent above a wrong one on the same question in 52.5% of 1,445 pairs (50% is chance).
- With texts swapped between questions the results are the same, as expected when there is no signal.

**Can this network find a clue at all? Yes** (`plant.py`, added after the result). A known clue was added to the first-answer text of right agents:

| Clue alone ranks right above wrong | Linear | MLP |
|---|---|---|
| 64.9% of pairs | +1.4 [-1.2, +4.0] | +2.9 [0.1, 5.6] |
| 77.0% of pairs | +9.1 [5.8, 12.4] | +10.4 [7.1, 13.6] |

So a clue of about 65% or stronger would probably have been seen. A weaker one could be missed.

**Limits:** one small frozen text model, long texts cut, vectors reduced to 32 or 64 numbers. The planted clue sat in a direction the reduction keeps; a real clue in a dropped direction would be missed. This does not show that the reasoning holds no information, only that this method cannot get it.
