# 15. Challenge test

**Date:** 2026-12-31. **Status:** done. **Cap:** $0.15. **Code:** `scripts/openrouter/challenge15.py`. **Data:** `experiments/challenge15_20261231/`.

## Plan (fixed before the run)
- The complete splits of experiment 11 where the right answer was proposed in round 0. On the others no proposed answer can be right, so they are not paid for and count as wrong for every method that picks a proposed answer.
- Each agent sees its own round-0 answer and one rival answer from the panel, without who or how many chose it, and gives a final answer. Same prompt as the saved private re-check plus one sentence naming the rival. One call per agent and rival.
- **Main test:** agents switch to the shown answer more often when it is right than when it is wrong. Difference in switching rate, bootstrap over questions, interval above 0. Also shown: the same against the saved re-check without a rival.
- **Voting rule:** net pull of an answer = share of agents shown it who switch to it, minus share of its own supporters who leave it. Highest wins; ties go to more first votes, then share credit. Compared with first vote and debate on all 161 splits.

## Results
496 calls, 103 questions, $0.075, all readable.

**Main test: passed.** Agents switch to the shown answer more often when it is right: +11.6 points [+3.0, +20.4].

| Rival shown | Calls | Switch to it | Same agents moved to it in the plain re-check |
|---|---|---|---|
| Right answer | 212 | 23.6% | 13.2% |
| Wrong answer, to a right agent | 228 | 11.4% | 7.0% |
| Wrong answer, to a wrong agent | 56 | 14.3% | 10.7% |

- Part of this exists without a challenge: the plain re-check gives +5.5 points [-1.3, +12.0]. The extra effect of the challenge is +6.2 [-2.2, +15.0], so it is not clear that naming the rival adds selectivity.
- Lone agents switch most: 40% to a right rival (60 calls), 21% away from their own right answer (52).

**Voting rule (net pull): not better than debate.** On all 161 splits: 36.0% right, first vote 32.3%, debate 37.9%. Minus vote +3.7 points [-1.2, +9.0]; minus debate -1.9 [-7.5, +3.7].

**Meaning.** Agents do recognise right answers somewhat without social pressure, so tau is at least partly real recognition. But three quarters of agents shown the right answer still refuse it, so one challenge is too weak a signal to decide a panel.

## What else the replies show (`extract.py`, exploratory, 103 questions where the right answer was proposed)
**1. Debate pressure drowns recognition.** Lone agents on 3-1 splits, same agent and same rival (the majority's answer):

| Majority's answer is | Agents | Switches when challenged privately | Switches in debate round 1 |
|---|---|---|---|
| Right | 32 | 41% | 97% |
| Wrong | 24 | 21% | 96% |

Privately, lone agents lean towards the right answer. In debate nearly all give in either way. Small groups; the difference was not tested.

**2. Two tests measure firmness better than one.**

| Agent | Agents | Right | Kept its answer in debate round 1 |
|---|---|---|---|
| Held in re-check and challenge | 298 | 56% | 73% |
| Held in re-check, fell to challenge | 61 | 30% | 31% |
| Wavered in re-check, held in challenge | 29 | 31% | 38% |
| Fell in both | 24 | 29% | 12% |

- Right agents hold more often than wrong ones on the same question: +16 points [+5, +26] in the challenge, +10 [+1, +19] in the re-check.
- Averaging both as firmness lowers the movement formula's error from 0.396 to 0.340 (gain 0.056 [+0.008, +0.100]). The new version's constant (1.94) was fitted on these same questions while the old one stayed at 1.39, which favours the new one slightly.

**3. A pressure-free tau.** Odds of switching to a right rival against a wrong one: log-odds 0.81 [0.22, 1.44]. V6-style fits of debate gave 0.5-0.6. Not directly comparable, and part of it may be own knowledge.

**4. It adds nothing clear to the voting rule.** Support + surprise 62.6% right, with net pull added 61.7%, debate 59.2% on the same questions. Net pull overlaps with surprise (correlation 0.44).

**Protocol idea:** challenge agents privately before they see any vote counts, then let only agents that held in both tests carry weight. Not tested.

## Private challenge, then a firmness-weighted vote (`firmvote.py`, free): failed
Main version fixed before running: an agent that held in both tests counts 1, any other 0.25. All 161 splits.

| Rule | Right | Minus debate, points |
|---|---|---|
| **Held both = 1, else 0.25 (main)** | 34.2% | -3.7 [-7.5, +0.0] |
| Held both only | 34.2% | -3.7 [-7.8, -0.3] |
| Held challenge = 1, else 0.25 | 33.9% | -4.0 [-7.8, -0.6] |
| Held re-check = 1, else 0.25 | 31.7% | -6.2 [-10.6, -2.2] |
| Half a point per test held | 32.9% | -5.0 [-9.0, -1.2] |
| First vote / debate | 32.3% / 37.9% | |

- Why: on 43 of the 56 challenged 3-1 splits all three majority agents held both tests, so weights cannot overturn them, and that majority was wrong in 17 of the 43. When the lone agent also held both, the majority was right 9 times and wrong 11.
- It also costs more: 0.143 cents per question for the two private tests, against 0.082 for debate on the same questions.
- Firmness-based votes also failed to beat debate in experiments 04, 05, 08 and 11. Firmness is useful for predicting how agents move, but too weak a sign of who is right to decide the vote.
