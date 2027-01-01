### Do arguments erode wrong or right answers?
- Question: We assume arguments only loosen grip on the own answer (-0.83) without pulling toward truth. What if they loosen grip unequally—shaking off wrong answers (quiet error detection) or right ones (plausible-sounding doubt)?
- Why it could matter: Since 66.5% of Q4 split agents start wrong, one fixed weight hides asymmetry. Selective weakening of wrong answers means text holds usable signal; weakening right answers means debate actively hurts.
- Test with the data above (exact comparison, formula or statistic): On Q4 full debate vs. votes-only, fit `(k + k_arg*arg + g0*right + g*arg*right)*own + J*peers + (b + b_arg*arg)*right` (`arg=1` full, `0` votes-only). Compare raw stay rates `P(next=own)` for `own=right` vs. `own=wrong` across both conditions.
- Prediction if the idea is true, with a rough number: `g` sits near **+0.6 to +1.0** if arguments catch errors (wrong own drops ~-1.1, right own ~-0.3, averaging ~-0.83), or **-0.5 to -0.9** if they seed doubt in right answers.
- Result that would kill it: `g` falls inside **[-0.3, +0.3]** (95% interval), meaning arguments loosen right and wrong own answers equally.
- Most likely boring explanation, and how to rule it out: Right answers have more agreeing peers, and isolated agents cave faster. Add `arg*own*peers_for_own` and refit only on symmetric **2-2 and 1-1-1-1** splits.

### Does a stubborn dissenter trigger real error detection?
- Question: In human groups, a consistent minority breaks premature anchoring and sharpens scrutiny even when biased. On the code review panels, does the planted always-reject reviewer (or different reviewer jobs) improve how well non-planted reviewers separate buggy from clean code?
- Why it could matter: It distinguishes pure conformity (flat score shift) from divergent thinking that improves judgment—hinting why polite medical debates stall after round 1.
- Test with the data above (exact comparison, formula or statistic): Using static-analyser labels, compute non-planted reviewers' `AUC` (chance clean code outscores buggy code) in round 1 vs. final round (`ΔAUC`). Fit `final_score ~ is_clean + planted + is_clean*planted + round1_score`; repeat comparing different-job vs. same-job panels.
- Prediction if the idea is true, with a rough number: Planted-reject panels lift `ΔAUC` by **+0.04 to +0.08** (positive `is_clean*planted` slope of **+0.25 to +0.40** on the 1–5 scale); different-job panels show a similar gain.
- Result that would kill it: `ΔAUC ≤ +0.02` and `is_clean*planted` is near zero or negative—just a uniform score drop.
- Most likely boring explanation, and how to rule it out: The rejecter knocks scores off the 5-point ceiling, mechanically widening spread. Restrict to programs with round-1 mean **≤ 4.0**, match round counts, and check a ceiling-clipped downward-shift simulation.

### Do changed prompts expose popularity traps?
- Question: Voting over all 11 Q3 protocols scores lower than debate alone (28.6% vs. 30.3%). Could popularity mix genuine knowledge with default-prompt anchoring lures, so answers gaining share under reworded prompts beat equally popular answers that lose share?
- Why it could matter: It attacks the wall directly: extra voting amplifies popular lures when accuracy hovers near 30%, while reframing shift could separate lures from truth with zero new model calls.
- Test with the data above (exact comparison, formula or statistic): Split each Q3 question's 20–40 single answers into halves (`pA`, `pB`). Set `Δ(a) = P_prompts(a) - pB(a)` from the ~20 changed first-round prompts. Fit a cross-validated within-question conditional logit predicting `is_right(a)` from `log(pA(a)) + Δ(a)`.
- Prediction if the idea is true, with a rough number: `Δ` gets a positive weight holding `log(pA)` fixed, raising held-out accuracy by **+2 to +4 percentage points**, strongest on high-`pA` lure questions.
- Result that would kill it: `Δ`'s coefficient overlaps zero and held-out accuracy gain is **≤ +0.5 points**.
- Most likely boring explanation, and how to rule it out: Noise-driven regression to the mean, or a few stronger prompts. Use split halves (`pA` vs. `pB`) and restrict `P_prompts` to prompts whose overall accuracy does not beat the single-sample baseline.

Best bet: Do arguments erode wrong or right answers? because it reuses Q4 directly, tests a hidden assumption in your core regression, and separates quiet error detection from doubt.
