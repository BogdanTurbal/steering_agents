# 13. New formula structures: support, second thoughts, surprise

**Date:** 2026-12-31. **Status:** exploratory. **Cost:** none. **Script:** `experiments/structures13_20261231/structures.py`.

510 splits from three sets (first 155, fresh 3-1 194, new 161). Each formula is fitted on two sets and scored on the third. We had looked at all three sets before, so this is not a clean test.

## A. How an agent moves
| Structure | Error | Gain over current |
|---|---|---|
| 1.4 F (current; F = firm supporters) | 0.345 | |
| 1.45 (F + 0.23 W), W = wavering supporters | 0.340 | +0.005 [-0.001, +0.011] |
| 0.24 mine + 1.4 F | 0.343 | +0.002 [-0.000, +0.006] |
| b F^g (snowball) | 0.345 | +0.000 [-0.003, +0.003] |

The constant is 1.38-1.45 whichever two sets it is fitted on. A wavering supporter counts for 0.21-0.26 of a firm one in every fold, but the gain is not clear.

## B. Which answer is right
Three inputs per answer:
- **T, support:** first votes.
- **D, second thoughts:** votes after the private re-check minus first votes.
- **S, surprise:** votes after debate round 1 minus the votes the 1.39 formula expects.

They are nearly uncorrelated: T-D -0.04, T-S +0.10, D-S -0.11. (T and firm supporters: 0.89.)

    score(o) = 0.1 T + 0.4 D + 0.25 S     (rounded; folds: T 0.07-0.11, D 0.28-0.46, S 0.22-0.29)

| Rule | Held-out error | Right, all splits | Minus debate |
|---|---|---|---|
| First votes | 0.774 | 34.2% | -4.9 [-7.5, -2.2] |
| Re-check votes | 0.750 | 37.5% | -1.5 [-4.1, +1.1] |
| Round-1 votes | 0.754 | 38.6% | -0.4 [-2.2, +1.4] |
| Surprise only | 0.765 | 38.6% | -0.4 [-2.5, +1.8] |
| **T + D + S** | **0.729** | 39.3% | +0.3 [-2.3, +2.8] |
| Real debate, up to 5 rounds | | 39.0% | |

- Best held-out error of the 11 tried: gain over votes +0.045 [+0.010, +0.080].
- Accuracy only equals debate. It needs a re-check and one debate round, so it is not cheaper than debate stopped at agreement.
- S is a gold-free stand-in for tau: an answer that wins more agents than social pressure explains.

## Head to head with debate (`versus.py`)
Weights fitted on the other two sets each time.

| Splits | n | First vote | Three-signal rule | Debate | Rule minus debate, points |
|---|---|---|---|---|---|
| All | 510 | 34.2% | 39.3% | 39.0% | +0.3 [-2.3, +2.9] |
| First data | 155 | 35.0% | 38.1% | 41.9% | -3.9 [-9.7, +1.6] |
| Fresh 3-1 | 194 | 35.1% | 38.7% | 37.6% | +1.0 [-2.1, +4.1] |
| New questions | 161 | 32.3% | 41.3% | 37.9% | +3.4 [-1.2, +8.1] |

- Rule minus first vote: +5.1 points [+1.9, +8.4].
- They disagree on correctness in 55 splits: only the rule right in 28, only debate in 27. Either one is right on 43.9%, so a perfect chooser between them would gain about 5 points.
- With the rounded weights the rule scores 40.8%, but those were rounded after seeing all the data, so 39.3% is the fair number.

## Cost, and cheaper versions (`cheaper.py`)
Cost per split question after round 0, debate stopped at agreement. Correction: we had called the full rule about as expensive as debate; on all 510 splits it costs a third more (0.164 against 0.123 cents).

| Debate needed | Splits | Rule | Debate |
|---|---|---|---|
| 1 round | 383 | 0.132 | 0.048 |
| 2 rounds | 77 | 0.229 | 0.192 |
| 3 or more | 50 | 0.312 | 0.591 |

So the rule is cheaper on hard questions: about half the cost at 3+ rounds. 10% of the questions make up 61% of debate's cost. Accuracy at 3+ rounds is equal (27% against 28%).

| Version | Right | Minus debate, points | Cost, share of debate |
|---|---|---|---|
| Full three-signal rule | 39.3% | +0.3 [-2.3, +2.9] | 133% |
| Full rule only if round 1 is not unanimous (25%) | 39.7% | +0.7 [-1.4, +2.6] | 82% |
| One round, then vote | 38.6% | -0.4 [-2.2, +1.4] | 57% |
| **Support + surprise from head counts, no re-check** | **40.1%** | +1.1 [-0.8, +2.9] | **57%** |

The last one replaces the 1.39 formula with expectations from first votes only (stay 1.32; 1/2/3 peers 1.10/2.29/3.50), so it needs one debate round and nothing else. Weights fitted on two sets, scored on the third. Exploratory: chosen after looking at all three sets.
