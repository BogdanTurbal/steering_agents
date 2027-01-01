# 21. What causes momentum?

**Date:** 2026-12-31. **Status:** done, versions A, B and C. **Budget:** $0.15 planned, raised to $0.25 with approval, $0.174 spent; version C $0.15 limit, $0.088 spent. **Folder:** `experiments/momentum21_20261231/`. **Script:** `scripts/openrouter/momentum21.py`.

## Question
In saved debates that stand at 2-2, the answer that has just gained votes gets about 65% of the next answers (Qwen4, 39 cases) instead of 50%. Agents see only the previous round, never the vote history, so they cannot follow the trend directly. Is the cause the question itself, or the written reasons?

## Plan (fixed before any result)
- **Cases:** all 39 saved Qwen4 debates at 2-2 after round 1 or later where exactly one of the two answers has just gained votes.
- **Version A:** the real next-round prompt, with votes and reasons.
- **Version B:** the same prompt with every reason removed, the agent's own included. Only the letters stay.
- Each of the 4 agents answers once per version: 312 calls, same model and settings as the saved debates.
- **Main number:** share of answers that go to the riser, in each version. Average per case, 95% interval by resampling cases. Answers outside the two count as not the riser; share among the two options is reported as well.
- **Reading:**
  - B above 50% (interval excludes 50%): the question alone is enough for momentum. Supports the hidden pull.
  - A above 50% and A - B above 0 (interval excludes 0): the reasons add to it.
  - A not above 50%: the saved effect does not repeat.
  - Anything else: unclear, said so.
- **Known limits:** 39 cases, one model. The cases come from the data where the effect was seen, but all answers are new. B also removes the agent's own reason, so an A - B gap would not say whose reasons matter.

## Results
| Share of answers that go to the riser | 39 cases |
|---|---|
| Saved debates | 0.654 [0.558, 0.744] |
| **A: votes and reasons** | **0.615 [0.526, 0.705]** |
| **B: letters only** | **0.481 [0.385, 0.577]** |
| A - B | +0.135 [0.000, 0.269] |

- **Momentum repeats:** A is above 50% with new answers.
- **The votes and the question alone show no momentum:** B is at 50%, and its interval excludes the 65% seen in the saved debates.
- **Reasons as the cause: borderline.** The interval of A - B touches 0, so by the plan this is unclear, though it points that way.
- In A, supporters of the riser keep their answer 59% of the time and supporters of the other answer 36%. In B: 32% and 35%.
- A and B do not agree on which cases favour the riser (correlation -0.03). A strong pull from the question should make them agree. With 4 answers per case this check is noisy.

**What it means for the model:** a pull from the question that acts the same with and without reasons does not explain momentum here. The pull must either work through the written reasons, or momentum has another cause. The evidence that a pull improves prediction (note 20) is separate and stands.

**How it was collected:** the first run stopped at the limit with 249 answers, because 36 answers were billed for about 24,700 tokens each (typical: 573; cause unknown). The other 63 were collected in a second run with the same settings. The first look, on incomplete data, gave A - B = +0.164 [0.007, 0.324].

**Limits:** 39 cases, one model. B also hides the agent's own reason, so it is not known whose reasons matter.

## Follow-up on saved data (free, exploratory)
**Agents do see traces of the past in the reasons.** 35% of Qwen4 agents who just switched write something like "my prior answer was wrong" (3% of those who kept their answer), and 42-49% cite support from peers. So the vote history is partly visible in words. Found by simple word patterns.

**But this wording does not carry momentum** (`leak.py`, Qwen4, 1,202 answers, 188 questions; weights in log-odds):

| Added to votes | Weight | Better prediction |
|---|---|---|
| Net votes gained last round | **+0.47 [0.31, 0.63]** | **+0.027 [0.007, 0.044]** |
| Peers who admit a change | +0.02 [-0.24, +0.28] | none |
| Peers who just switched, with net gain included | -0.06 [-0.44, +0.23] | none beyond net gain |

What counts is the net gain, not who switched. Qwen3.8 shows the same pattern (gain +0.58 [0.44, 0.85], 33 questions).

**Peers' reasons are not needed** (`hidden.py`, same 155 questions and first answers):

| Saved debates | Gain weight | 2-2 cases: share to the riser |
|---|---|---|
| With reasons | +0.56 [0.28, 0.95] | 0.611 (9 cases) |
| Peers' reasons hidden, own reason visible | **+0.37 [0.15, 0.69]** | 0.717 [0.583, 0.850] (15 cases) |

Momentum is still there. In version B above, where the agent's own reason was hidden too, it was not seen. Together this points to **the agent's own written reason**. This compares different cases, so it needs a direct test: own reason visible, peers' reasons hidden, on the 39 cases.

**PySR was not used.** Boosted trees with all nine features, wording included, predict worse than the simple votes + gain rule (0.544 against 0.481), so there is no sign of a richer formula to find in this data. An earlier search had already found a rule with vote gain in it (note 18).

## Version C: own reason only (plan fixed before any result)
Same 39 cases, 4 agents each, 156 calls, hard stop at $0.15. Each agent sees all votes and its own reason, but no reasons from peers.
- **Main number:** share of answers that go to the riser in C, 95% interval by resampling cases.
- **Own reason is enough** if the interval of C is above 50%. **C - B** above 0 (interval excludes 0) is the stronger proof.
- **Own reason is not enough** if C is near 50% and its interval excludes 61.5% (version A).
- Anything else is unclear.
- Also reported: how often supporters of the riser and of the other answer keep their answer. The explanation predicts a gap in C as in A.

### Results of version C
All 156 answers, $0.088. **Passed both tests.**

| What agents see | Riser's share | Riser's supporters keep their answer | Supporters of the other answer keep theirs |
|---|---|---|---|
| A: votes and all reasons | 0.615 [0.526, 0.705] | 59% | 36% |
| **C: votes and own reason** | **0.654 [0.564, 0.737]** | **67%** | 35% |
| B: votes only | 0.481 [0.385, 0.577] | 32% | 35% |

- **C - B: +0.173 [0.064, 0.282].** An agent's own written reason is enough to carry momentum.
- C - A: +0.038 [-0.058, +0.135]. No sign that peers' reasons add momentum.
- **The own reason helps one side only.** It doubles how often supporters of the riser stay (32% to 67%) and does nothing for the others (35% and 35%). Gap in C: 0.321 [0.154, 0.487].

**Open:** why the reasons on the riser's side hold and the others do not. Possible: the question favours the riser, so a stronger case can be written for it. Or reasons written by agents who just switched already answer the rival answer. Not tested.

**Limits:** 39 cases, one model, 2-2 votes only. The cases were picked because one answer had just risen, but all answers in A, B and C are new. Total cost of experiment 21: $0.262.

## Who holds the rising answer? (free, `holders.py`)
Same answer, same round: agents who just switched to it against long-time supporters. Difference in how often they keep it: **+0.002 [-0.055, +0.059]** (Qwen4 saved debates, 155 questions); +0.009 [-0.122, +0.151] (Qwen3.8, 30 questions). Version C: +0.025 [-0.125, +0.189].

So reasons written by fresh switchers are not noticeably stronger. What matters is which answer it is, not how the agent came to it. This leaves the question's pull as the leading explanation. The model rebuild is in note 22.
