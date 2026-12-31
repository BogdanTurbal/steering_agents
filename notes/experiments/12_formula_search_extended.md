# 12. Extended PySR search

**Date:** 2026-12-31. **Status:** done. **Cost:** none (local). **Folder:** `experiments/pysr12_20261231/`.

## The constant
The best value is 1.39 [1.19, 1.66] on the first data, 1.47 [1.28, 1.72] on the fresh 3-1 splits, 1.43 [1.29, 1.61] on both. The data cannot tell e/2 = 1.359, ln 4 = 1.386 and sqrt 2 = 1.414 apart: errors differ by at most 0.0003 on both sets together. It is an estimate for this model and prompt, not a mathematical constant. ln 4 is handy because it reads "each firm supporter multiplies the odds by 4".

## Plan (fixed before seeing experiment 11's results)
- **Search data:** first data and fresh 3-1 splits together. **Test, once:** the new questions of experiment 11, which the search never sees.
- **Changes from experiment 09:** more data; more operators (min, tanh, square, and cond(x, y) = y if x > 0, else 0); new inputs: rival (most firm supporters of any other option) and movers (other agents who moved to it alone). The blind-comparison input is dropped because the new questions do not have it.
- **Search A, how agents move:** as before. Success: beats the frozen 1.39 formula on the new questions, interval above 0.
- **Search B, which answer is right:** inputs per option are votes, firm supporters, votes after the private re-check, and the strongest rival's votes and firm supporters. Uses the answer key to fit, not to apply. Its result is a voting rule. Success: more accurate than vanilla debate on the new splits, interval above 0. About 230 usable questions is little for a search, so a null result is likely.
- **Choosing a formula:** 5-fold validation by question with constants refitted; take the simplest whose paired gap to the best is within one standard error.

## Results
**Are the inputs enough?** (`enough.py`, search data only.) For movement nearly: tree models reach 0.314-0.315 against 0.325 for the one-constant formula. For correctness no: flexible models pick right 54-55%, a linear model 58.4%, real debate 58.2%, and text features (length, hedging, numbers) add almost nothing.

**Search A (movement): failed.** Picked min(-0.45 x rival^2, own - rival). New questions: error 0.404 against 0.389 for 1.39 x firm supporters, gain -0.016 [-0.033, +0.002]. The best longer formula was clearly worse (-0.021 [-0.037, -0.006]). The simple formula stands.

**Search B (which answer is right): failed.** Picked min(votes, revotes - firm), i.e. answers that gained newcomers. New splits: 33.1% right, vote 32.3%, debate 37.9%; minus debate -4.8 points [-11.1, +1.5].

More operators and data did not help: longer formulas fitted noise.
