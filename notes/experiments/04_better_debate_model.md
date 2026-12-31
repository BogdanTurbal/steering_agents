# 04. Towards a better debate model

**Date:** 2026-12-30. **Cost:** none (reuses experiment 03). **Scripts:** `model_v2.py`, `model_v3.py`, `model_v3_final.py` in `experiments/split155_20261230/`.

## What the V6 model describes
One agent choosing its next answer. It weighs what it believes alone (theta), what it said last round (kappa), how many peers hold each option (lambda), and an unexplained pull towards the right answer (tau). A debate is this choice repeated for four agents and five rounds. Tau needs to know the right answer.

## Tried
Error is the average surprise (log-loss) at each agent's round-1 answer, 620 choices on 155 questions; lower is better. Fitted on 90% of questions and scored on the other 10%, ten times. Gains are against V6 without tau, which scores 0.523 for plain debate and 0.452 for labels-only.

| Added to V6 without tau | Gain, plain debate | Gain, labels-only | Verdict |
|---|---|---|---|
| tau (uses the right answer) | 0.006 [-0.010, +0.021] | 0.008 [-0.006, +0.022] | unclear |
| Checking preference (blind comparison votes) | 0.012 [-0.012, +0.036] | 0.001 [-0.011, +0.013] | unclear |
| Round-0 token count as stubbornness | -0.002 [-0.006, +0.002] | -0.001 [-0.010, +0.007] | no |
| **What the agent does alone** (solo revision, round 1) | **0.024 [+0.004, +0.046]** | **0.025 [+0.007, +0.043]** | yes, in both |

Adding the checking preference moved tau only from 0.46 to 0.40, so it does not explain discernment.

## Main finding: agents are not equally firm
Share of agents keeping their answer after debate round 1:

| Peers who agree | Plain debate: wavers alone | Plain debate: holds alone | Labels-only: wavers alone | Labels-only: holds alone |
|---|---|---|---|---|
| 0 | 0% (47) | 22% (113) | 11% (47) | 40% (113) |
| 1 | 50% (24) | 60% (160) | 38% (24) | 72% (160) |
| 2 | 65% (34) | 95% (242) | 91% (34) | 98% (242) |

Numbers in brackets are agents. "Holds alone" means it kept its answer when asked to re-check it with no peers present, in a separate run.

- On the same question, right agents hold alone more often than wrong ones: +11 points [+1, +21], 109 questions. Firmness carries some information about being right, and measuring it does not need the answer key.
- V6 gives every agent the same persistence. Its "copying gains nothing" result needs exactly that; with unequal firmness, firm agents have more influence.

- Panel level: adding firmness improves the prediction of which answer plain debate ends on, squared error 0.158 to 0.129 (gain 0.029 [+0.001, +0.058]). For labels-only the gain is 0.022 [-0.002, +0.047].
- Giving firm agents double votes did not raise accuracy (-0.1 points [-0.9, +0.6] vs the vote).
- **Fresh test in [05](05_confirm_lone_dissenter.md):** the model gain narrowly missed its success rule; the link between firmness and being right repeated.

## Other finding: repeated checks share mistakes
Eight blind comparisons of the same pair carry about as much information as 2.2 independent ones (correlation 0.37). That fits the result that asking 8 times did no better than asking once.

## Proposed model (v2)
Replace the single persistence kappa with a per-agent firmness, measured by one private re-check before the debate. Keep theta and lambda. Keep tau as an honest "not yet explained" term: it stays positive in the labels-only fit (0.44 [0.17, 0.83]) and is unclear in plain debate (0.37 [-0.02, 0.74]).

## Limits
- Exploratory: several ideas were tried on the same 155 questions. The effect appears in two separate debate runs, but they share questions and round-0 answers.
- A private re-check may partly measure own knowledge rather than character.

## Fresh check of the full debate, 2026-12-30
**Scripts:** `experiments/confirm31_20261230/model_v2_fresh.py`, `flip.py`. No new cost.

**Question:** on a 3-1 split, does the majority's answer survive five rounds? Fitted on the 92 old splits, frozen, scored on the 194 fresh ones (it survived 90%).

| Model | Squared error | Gain over count [95% CI] | Ranking (AUC, 0.5 is chance) |
|---|---|---|---|
| Count only | 0.090 | | 0.50 |
| Count + right answer known (stand-in for V6's tau) | 0.088 | +0.002 [-0.006, +0.010] | 0.62 |
| Count + firmness (v2) | 0.076 | +0.014 [-0.005, +0.033] | 0.79 |

The error gain is not clear on its own. The ranking and the flip rates (output of `flip.py`) carry the finding: debates flip mostly when someone in the majority wavers alone.

**Tau is still needed.** All round-1 choices pooled (349 questions, 1,396 choices): tau 0.60 [0.31, 0.89] with equal firmness, 0.52 [0.27, 0.81] with firmness added. Firmness explains who moves, not why moves favour the right answer. Own knowledge is left out of both fits, because the fresh questions have no extra solo answers, so part of tau may be own knowledge.

    old flips: some majority waver 12/25, all hold 1/67, diff 0.47 [0.27, 0.67] | share of all flips explained 0.92
       majority waver majority right 0.32 lone right 0.44 neither 0.24
       majority hold majority right 0.36 lone right 0.28 neither 0.36
    fresh flips: some majority waver 11/27, all hold 8/167, diff 0.36 [0.17, 0.56] | share of all flips explained 0.58
       majority waver majority right 0.15 lone right 0.63 neither 0.22
       majority hold majority right 0.38 lone right 0.23 neither 0.38
    fresh AUC 0.79 [0.67, 0.89]

## Candidate protocol from this (found after looking, not confirmed)
After round 0, each agent re-checks alone. On a 3-1 split, if any majority agent changes its answer, take the lone answer; otherwise keep the majority. Accuracy on 3-1 splits (`rule_waver.py`):

    old 92 vote 0.348 debate 0.413
       majority wavers -> lone                  0.380 used 25 | vs vote +0.033 [-0.065, +0.120] | vs debate -0.033 [-0.109, +0.033]
       majority wavers and lone holds -> lone   0.402 used 20 | vs vote +0.054 [-0.022, +0.141] | vs debate -0.011 [-0.076, +0.054]
    fresh 194 vote 0.351 debate 0.376
       majority wavers -> lone                  0.418 used 27 | vs vote +0.067 [+0.021, +0.113] | vs debate +0.041 [-0.005, +0.088]
       majority wavers and lone holds -> lone   0.412 used 24 | vs vote +0.062 [+0.021, +0.108] | vs debate +0.036 [-0.005, +0.077]
    both 286 vote 0.350 debate 0.388
       majority wavers -> lone                  0.406 used 52 | vs vote +0.056 [+0.014, +0.098] | vs debate +0.017 [-0.021, +0.056]
       majority wavers and lone holds -> lone   0.409 used 44 | vs vote +0.059 [+0.021, +0.098] | vs debate +0.021 [-0.014, +0.056]

The rule was thought of after seeing both data sets, so neither is a clean test. It needs fresh questions.
