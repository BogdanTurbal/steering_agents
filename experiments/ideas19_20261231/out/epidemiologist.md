### Invisible-peer conformity is prior confounding
- Question: Is private re-check's peer weight (0.41) and part of debate's round-0-to-1 gain (+4.3–4.5%) just regression to the model's prior after selecting splits?
- Why it could matter: Challenges two assumptions: hidden peers "pull," and round 1 debate creates the gain. Selecting splits keeps runs where random noise pushed votes away from the model's mode, so any second pass drifts back.
- Test with the data above (exact comparison, formula or statistic): On Q3 splits, estimate each option's prior `p_fresh(a|q)` from the 20–40 fresh samples. Fit `next ~ k*own + J*peers + b*log(p_fresh)` with and without `p_fresh`. Compare round-0-to-1 accuracy jumps when round-0 majority matched vs missed `argmax(p_fresh)`. On Q4, compare accuracy of round 0, private re-check, and round-1 debate on the same splits.
- Prediction if the idea is true, with a rough number: Adding `p_fresh` cuts Q3 `J` by ~0.3–0.5; private re-check captures ~2–3 of Q4's +4.3% gain; Q3 splits missing `argmax(p_fresh)` jump ~8–15% while matching splits gain ~0%.
- Result that would kill it: Private re-check gains <0.5% over round 0, and adding `p_fresh` shifts `J` and the matching/missing split gains by <10%.
- Most likely boring explanation, and how to rule it out: Re-checking gives extra thinking time. Rule it out on Q3 by comparing round-0-to-1 moves to a zero-thinking null that simply draws a fresh sample from `p_fresh`.

### Framing invariance separates truth from popularity
- Question: At fixed popularity, are right answers less sensitive to the ~20 changed first-round prompts than wrong-but-popular traps?
- Why it could matter: Directly attacks the wall. Popularity mixes knowledge with phrasing shortcuts. Editing prompts shifts surface framing without changing medical truth—testing causal invariance even on unanimous runs (50% right).
- Test with the data above (exact comparison, formula or statistic): On Q3 (200 questions × 2 runs × ~20 prompts), define excess framing variance `D = V_between - V_within` for each option's first-round share (variance across prompts minus variance between the 2 identical-prompt runs). Fit within-question conditional logit: `is_right ~ b1*log(p_fresh) + b2*mean_prompt_share + b3*D`. Compare top-1 accuracy against majority vote and on unanimous items.
- Prediction if the idea is true, with a rough number: `b3` is clearly negative, adding ~2–5 points over popularity alone and lifting unanimous-item separation by >5 points.
- Result that would kill it: `b3` is near zero (95% CI spans 0; AUROC gain <0.01 over `p_fresh`).
- Most likely boring explanation, and how to rule it out: Mid-range shares vary more than extreme ones (binomial variance). Subtracting `V_within` removes pure sampling noise; also compare `D` inside narrow bins of `mean_prompt_share` (e.g., 30–50%).

### Blind pushes break wrong inertia faster
- Question: Do arguments—and the planted always-reject code reviewer—show zero average pull to truth only because they loosen wrong beliefs more than right ones?
- Why it could matter: Challenges the claim that arguments carry no truth effect. The pooled model `k*own + J*peers + c*right` forces equal loosening of `own`; when the right answer is a minority, symmetric peer pressure hides any asymmetric help.
- Test with the data above (exact comparison, formula or statistic): In code review (planted rejector is independent of static analyser labels), compute `DiD = (Δ_planted,bug − Δ_control,bug) − (Δ_planted,clean − Δ_control,clean)` with `Δ = final − round_0` score. In Q4 (full vs votes-only debate), fit `logit P(switch) ~ visible_args + own_is_right + visible_args*own_is_right + peers_for_own`.
- Prediction if the idea is true, with a rough number: Code review `DiD` is negative (~−0.3 to −0.5 score points: blind rejection drops buggy code more). Q4's interaction has odds ratio ~0.6–0.8 (arguments loosen wrong answers more).
- Result that would kill it: Code review `DiD` lies within ±0.1 (CI spans 0), and Q4's interaction odds ratio sits inside [0.9, 1.1].
- Most likely boring explanation, and how to rule it out: Wrong agents have lower initial certainty, so any nudge moves them more. Control for round-0 score and spread (code review), and `own`'s round-0 share plus token count (Q4) inside the interaction.

Best bet: Framing invariance separates truth from popularity because it is the only test that directly targets the wall using an exogenous intervention (20 prompts × 2 runs) you already have.
