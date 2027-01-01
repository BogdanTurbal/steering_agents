### Round-1 gain is just tie-breaking
- Question: Is the debate accuracy jump (Q4: 33.5% to 37.8%; Q3: 27.9% to 32.4%) mostly an artefact of ties in 4-agent splits, not information sharing?
- Why it could matter: Nearly all gain happens in round 1 (Q4: +4.3 of +5.5 points; Q3: +4.5 of +4.9). With 4 agents and 10 options, debate may merely break ties toward the model's favorite option.
- Test with the data above (exact comparison, formula or statistic): Stratify Q4 and Q3 splits by round-0 vote pattern (`3-1`, `2-2`, `2-1-1`, `1-1-1-1`). Compute `Gain = Acc(round 1) - E[Acc(round 0)]`, weighting an `m`-way tie by `1/m`. On Q3, compare `Acc(round 1)` and `Acc(round 5)` to `Acc(argmax of 20-40 fresh samples restricted to round-0 candidates)`.
- Prediction if the idea is true, with a rough number: `Gain` on `3-1` splits is `-2` to `+1` points, ties supply `70-90%` of the `+4.5`-point jump, and Q3's popularity tie-breaker hits `32-34%`.
- Result that would kill it: Round 1 gains `>=3` points on `3-1` splits alone, or beats Q3's popularity tie-breaker by `>3` points overall.
- Most likely boring explanation, and how to rule it out: Round 0 used one random or alphabetical tie-break. Replace it with exact `1/m` expectation and inspect `3-1` splits separately.

### Argument effect is logit temperature
- Question: Is the claim that arguments only weaken `own` (`-0.83 [-1.20, -0.49]`) just longer text shrinking all softmax weights uniformly?
- Why it could matter: Logit weights are only identified up to scale. Multiplying every weight by `~0.65` cuts `own` (`~2.4`) by `-0.8` while shrinking `right` (`~0.6`) by only `-0.2`, which hides inside noise.
- Test with the data above (exact comparison, formula or statistic): In Q4 vote-only versus full debate, fit `softmax(k*own + J*peers + c*right)` and compare `J_full/J_vote`, `k_full/k_vote`, and `c_full/c_vote` (or one shared scale factor `s`). Also regress staying on `own` against peer-argument token count inside full debate.
- Prediction if the idea is true, with a rough number: `k`, `J`, and `c` all drop `20-35%` (ratios move `<15%`), and `k` falls `0.2-0.5` per doubling of peer token count.
- Result that would kill it: `k` drops `~0.8` while `J` stays flat or rises (`J/k` up `>30%`), and token count does not lower `k`.
- Most likely boring explanation, and how to rule it out: Longer arguments reflect genuinely stronger evidence. Check whether `k` drops with token count even when peer arguments favor wrong answers.

### Hidden pull is run-level drift
- Question: Does the per-debate "hidden pull" reflect a fixed property of the question, or just each run's early random flips?
- Why it could matter: Fitting one pull post hoc to one debate absorbs pure coin-flip lock-in as momentum. That explains why a shared pull predicted `87%` cross-protocol agreement versus `60%` measured.
- Test with the data above (exact comparison, formula or statistic): On Q3 (200 questions x 2 runs), compare same-protocol repeat agreement `P_same = P(final_run1 == final_run2)` to cross-protocol `P_diff` (`60%`). Fit pulls per run and compare within-run split-half `r(u_early_run1, u_late_run1)` to cross-run `r(u_run1, u_run2)` inside the same protocol.
- Prediction if the idea is true, with a rough number: `P_same` is `58-68%` (far below `87%`), and `r_cross` is `0.1-0.3` versus `r_within >= 0.6`.
- Result that would kill it: `P_same > 80%` while `P_diff` stays `60%`, with `r_cross >= 0.7`.
- Most likely boring explanation, and how to rule it out: Plain sampling noise lowers `P_same`. Check whether `P_same` falls more from round 1 to round 5 on `2-2` ties than on `3-1` splits, matching path-dependent lock-in.

Best bet: Round-1 gain is just tie-breaking because one quick breakdown tests the study's main positive result with existing vote counts.
