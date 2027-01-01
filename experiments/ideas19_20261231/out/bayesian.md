### Is the 0.60 truth weight confounding?
- Question: Is the apparent pull toward the right answer (0.60 alone, 0.64 in debate) just confounding by the model's prior $p$?
- Why it could matter: An invisible peer already gets weight 0.41 from the shared latent pull. On splits, drifting back toward the high-$p$ mode mimics truth-finding and could explain the 33.5%→37.8% jump with zero error correction.
- Test with the data above (exact comparison, formula or statistic): On Q3, compute smoothed prior $\hat{p}_a=(n_a+0.5)/(N+5)$ from the 20–40 independent samples. Fit round-2 vote share softmax on `v_1(a) + b_right*I[a=right]`, then add `b_p*log(p_hat_a)` and compare `b_right` (also repeat controlling for agent-level `own` on Q4 if using blind pairwise win-rates as a rough $\hat{p}_a$ proxy). On Q4, compare split accuracy of private re-checks alone against debate round 1.
- Prediction if the idea is true, with a rough number: `b_right` drops from ~0.60 to <0.25 (or crosses 0) after adding `log(p_hat_a)`; Q4 private re-checks capture ~2–4 of the +4.3 pp split gain.
- Result that would kill it: `b_right` stays ~0.5–0.6 (95% CI >0.3) after controlling for `log(p_hat_a)`, and private re-checks gain ~0 pp.
- Most likely boring explanation, and how to rule it out: Finite-sample noise in $\hat{p}_a$ weakens `b_p`, leaving leftover signal in `b_right`. Subsample 10, 20, and 40 draws (or split samples in half) to verify `b_right` shrinks monotonically as sample size grows.

### Is popularity a sufficient statistic?
- Question: Given the single-sample distribution $\hat{p}_0$, do debate and the ten protocols carry zero extra bits about the truth?
- Why it could matter: By the Data Processing Inequality, if every protocol only re-encodes $p_0$, then $I(Y;\text{protocols}\mid p_0)=0$. No voting rule, formula, or reasoning readout could ever beat $\arg\max \hat{p}_0$.
- Test with the data above (exact comparison, formula or statistic): On Q3 (200 questions), compare $\arg\max_a \hat{p}_0(a)$ accuracy against debate (30.3%) and the 11-protocol vote (28.6%). Using leave-one-question-out cross-validation, measure log-loss gain from adding each protocol's vote share to a conditional logit already containing `log(p_hat_0(a))`. Also measure the win rate whenever a protocol overturns $\arg\max \hat{p}_0$.
- Prediction if the idea is true, with a rough number: $\arg\max \hat{p}_0$ ties or beats every protocol (~31–34%), CV log-loss gain from all 11 protocols is within ±0.01 nats, and overturns win <45%.
- Result that would kill it: Any protocol cuts CV log-loss by >0.03 nats beyond `log(p_hat_0)` and wins >55% of overturns.
- Most likely boring explanation, and how to rule it out: Protocols add extra samples beyond the 20–40 baseline, or win by chance on 200 questions. Check whether the same protocol wins across both independent runs per question, and test downsampled $\hat{p}_0$.

### Can prompt invariance expose framing bias?
- Question: One prompt cannot separate knowledge from wording bias—does stability across the ~20 changed prompts identify truth better than popularity?
- Why it could matter: Debate under one wording only observes $\text{logit } p(a\mid q,z_0)=\text{truth}(a,q)+\text{bias}(a,q,z_0)$. Rewording varies $z$ while fixing truth, exposing brittle distractors that collapse under another prompt.
- Test with the data above (exact comparison, formula or statistic): On Q3, from smoothed first-round vote shares per prompt and run, compute each option's mean probability $\bar{p}_{q,a}$, mean log-probability $\bar{\ell}_{q,a}=\frac{1}{M}\sum_z \log \hat{p}_{q,a,z}$, and excess between-prompt variance $V_{q,a}$ (variance across prompts minus half the mean squared gap between the two runs of each prompt). Compare $\arg\max_a \bar{\ell}_{q,a}$ vs $\arg\max_a \bar{p}_{q,a}$, and test `b_V` in a conditional logit with `log(p_bar)` and `V`.
- Prediction if the idea is true, with a rough number: `b_V < 0` (1 SD higher $V$ cuts right-answer odds ~20–30%), and $\arg\max_a \bar{\ell}_{q,a}$ beats $\arg\max_a \bar{p}_{q,a}$ by ~2–5 pp.
- Result that would kill it: `b_V` ≥ 0 and $\bar{\ell}$ stays within ±1 pp of $\bar{p}$, meaning bias persists across all 20 prompts.
- Most likely boring explanation, and how to rule it out: Mid-range probabilities naturally show higher variance and mark harder questions. Fit conditional logit within each question and subtract the run-to-run variance from $V$.

Best bet: Is popularity a sufficient statistic? because one fast Q3 check tells you whether any protocol can beat single-sample popularity at all.
