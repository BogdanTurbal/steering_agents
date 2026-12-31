# 08. Can one hidden confidence explain debate?

**Date:** 2026-12-30. **Status:** step 1 done; step 2 not run. **Cost:** none. **Scripts:** `confidence.py`, `tau_where.py` in `experiments/split155_20261230/`.

## Idea and stop rule (stated before running)
Replace stubbornness, firmness, switching alone and own knowledge with one confidence per agent. If tau stays near 0.5 with better confidence scores, confidence is not the explanation. Step 2 (separate re-checks, up to $0.15) only if step 1 looks good.

Confidence h = share of the 5 solo re-check rounds in which the agent still gave its round-0 answer. Own knowledge = 4 fresh solo answers.

## Fitting
Maximum likelihood on each agent's round-1 answer (620 choices, 155 questions), with a small ridge penalty. Error is log-loss on held-out questions (10 folds). Tau ranges: bootstrap over questions. Prediction columns exclude tau.

| Model | Terms | Error, debate | Error, labels-only | Tau if added: debate | Tau if added: labels-only |
|---|---|---|---|---|---|
| V6 | 5 | 0.523 | 0.452 | 0.46 [0.05, 0.78] | 0.51 [0.22, 0.85] |
| Current (one re-check) | 7 | 0.499 | 0.427 | 0.43 [-0.01, 0.73] | 0.48 [0.20, 0.82] |
| Graded own confidence | 6 | 0.492 | 0.416 | 0.42 [-0.05, 0.74] | 0.47 [0.20, 0.79] |
| Confidence sum only | 3 | 0.499 | 0.472 | 0.31 [-0.11, 0.66] | 0.31 [0.02, 0.67] |
| Confidence sum + head count | 4 | 0.479 | 0.443 | 0.42 [0.01, 0.73] | 0.45 [0.17, 0.76] |

## Findings
- **Tau is not explained by confidence.** It stays at 0.42-0.47 in the better-fitting models, and at 0.39 / 0.48 with every signal plus blind-check votes. Ranges are wide, so partial shrinkage is possible.
- **A simpler model predicts well.** Four terms: score(o) = 1.81 x own confidence + 0.72 x peers on o + 0.78 x their summed confidence + 0.09 x own knowledge (debate fit). Gain over V6: +0.045 [+0.008, +0.083] in debate, but only +0.009 [-0.028, +0.048] in labels-only.
- Right agents are more confident than wrong ones on the same question: +0.146 [+0.038, +0.253], 109 questions.
- **Weighted votes do not match debate.** Over 400 questions: plain vote 44.3%, confidence-weighted 45.0%, all solo answers pooled 45.6%, debate 47.0%. Confidence-weighted minus debate: -2.0 [-3.9, -0.2].
- **Where tau acts.** In labels-only debate it sits in adopting a right answer a peer proposed (1.02 [0.40, 1.64]), not in keeping one's own (-0.05 [-0.61, 0.53]). Plain debate does not separate the two (0.55 [-0.09, 1.28] and 0.35 [-0.28, 0.97]). Found after looking; the difference itself was not tested.

## Reading (hypothesis)
Seeing that a peer chose an option makes an agent reconsider it, and right options survive this better than wrong ones. That signal is not in what agents do alone, which would be why private confidence cannot replace debate.

## Proposed next test (not run)
Show an agent one alternative answer as a neutral suggestion, without saying who or how many chose it. Compare switching to right against wrong suggestions. If right ones win clearly, the switching rate is a measurable replacement for tau.
