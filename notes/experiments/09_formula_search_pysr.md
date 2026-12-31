# 09. Formula search with PySR

**Date:** 2026-12-30. **Status:** done. **Cost:** none (local). **Data and scripts:** `experiments/pysr09_20261230/`.

## Plan (fixed before the search)
- **Target:** the score of each option in an agent's round-1 choice. Loss is the softmax log-loss over the options.
- **Inputs, none using the right answer:** own (is it my answer), peers (0-3 on it), firm (my answer and I kept it alone), alone (what I answered in the re-check), firmpeers (peers on it who kept it alone), check (share of blind comparisons it won).
- **Search data:** the 155 old split questions, plain debate, 620 choices. Six searches, each on a random two thirds of the questions.
- **Choosing:** refit each formula's constants with 5-fold validation by question on the old data. Take the simplest formula within one standard error of the best.
- **Test, once:** the chosen formula on 776 choices from 194 fresh 3-1 splits, against the V6-style and current formulas fitted on the same old data. Success: 95% interval of the gain over the current formula above 0.
- The fresh set was already used to look at firmness, so it is untouched by this search but not by our earlier choices of inputs. It contains only 3-1 splits.
- The aim is a formula for how agents move. It cannot explain tau, because no input carries the right answer.

## Results
Six one-minute searches gave 61 distinct formulas. The rule picked a formula with one constant:

    score(o) = 1.39 x (number of agents, me included, who hold o firmly)

| Formula, fitted on old data | Constants | Error, old (validated) | Error, fresh | Fresh gain over current [95% CI] | Error, labels-only (not refitted) |
|---|---|---|---|---|---|
| V6-style | 4 | 0.517 | 0.237 | -0.010 [-0.022, +0.001] | 0.478 |
| Current | 6 | 0.490 | 0.227 | | 0.453 |
| **Picked by the search** | 1 | 0.464 | 0.207 | **+0.021 [+0.005, +0.037]** | 0.480 |
| Hand-made: own, peers, firm, firmpeers | 4 | 0.463 | 0.204 | +0.023 [+0.013, +0.034] | 0.450 |
| Best validated score (longer, exploratory) | 2 | 0.438 | 0.212 | +0.015 [-0.010, +0.039] | 0.491 |

- **Success rule met.** One constant beats the six-constant current formula on fresh splits.
- Each firm backer multiplies an option's odds by about 4 (exp(1.39)).
- The gain comes from adding *peers'* firmness. The hand-made linear formula with the same inputs does as well, so the search's contribution is showing how little is needed.
- The longest formulas did not do better on fresh data.

## Limits
- Agents are not told who is firm. The count may work because firm agents argue better, or because their answers are simply more plausible.
- With arguments hidden, the picked formula is worse than the current one (0.480 against 0.453), so it is specific to full debate, or at least needs refitting.
- Fresh data covers 3-1 splits and round 1 only.
- It describes how agents move, not who is right. "Only firm agents vote" scored 44.4% in experiment 04, level with the plain vote and 2.6 points below debate.
- A first trial exploited float rounding in the loss. Fixed before the real search and checked against an independent calculation (`check_loss.py`).

To rerun, `run.sh` needs a Python environment with `pysr`; the temporary one was deleted to save disk space.
