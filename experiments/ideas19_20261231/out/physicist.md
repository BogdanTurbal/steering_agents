### Replica overlap and fake momentum
- Question: Is the "hidden pull" really a property of the question, or just spontaneous symmetry breaking frozen from each debate's own first round?
- Why it could matter: A fixed per-question pull predicted 87% agreement across protocols, yet you measured 60%. If there is no shared question pull, searching for one is chasing noise — and averaging 11 protocols cannot cancel errors that come from each run picking its own arbitrary winner.
- Test with the data above (exact comparison, formula or statistic): On Q3 (200 questions, 2 runs, 11 protocols, 20–40 fresh samples), compute three final-answer agreement rates (overlaps):
  - $q_{\text{diff}}$: two different protocols in the same run (already 60%).
  - $q_{\text{same}}$: the same protocol across run 1 and run 2.
  - $q_{\text{null}}$: simulated two-run overlap from your softmax rule using only $k$, $J$, and $h_i = \log p_i$ from fresh samples (zero extra pull).
  Also compare round-to-round vote momentum, $\text{Corr}(\Delta n_i(t), \Delta n_i(t+1))$, in Q4 full-text vs. votes-only debates.
- Prediction if the idea is true, with a rough number: $q_{\text{same}} \approx q_{\text{null}}$ (within 3–5 points), far below 87%; $q_{\text{diff}}$ stays near 60% because protocols break symmetry differently; and Q4 momentum drops by 30–50% in votes-only debates because shared round-1 text creates the apparent pull.
- Result that would kill it: $q_{\text{same}}$ beats $q_{\text{null}}$ by 10+ points, or Q4 momentum is unchanged between full-text and votes-only debates.
- Most likely boring explanation, and how to rule it out: Different protocols have systematic fixed biases (e.g., courtroom favors contrarians). Rule it out by comparing $q_{\text{same}} - q_{\text{null}}$ separately for each protocol and checking whether $q_{\text{same}}$ stays low even for debate itself.

### Sticky right answers, not pull
- Question: You tested whether the right answer gets an extra *push* (0.60 → 0.64). What if it instead has a lower effective temperature — harder to *leave* once held — violating detailed balance?
- Why it could matter: In physics, a state with zero extra pull still wins when particles leave it more slowly (kinetic trapping). Votes ignore the difference between entering fast and leaving slowly, so asymmetric switching rates could separate right from wrong answers where votes tie.
- Test with the data above (exact comparison, formula or statistic): On Q3 and Q4, fit a stay regression across rounds:
  $$\text{logit}\,P(\text{stay}) = k_0 + k_R \cdot \mathbb{1}_{\text{right}} + \alpha\, n_{\text{own}} - \beta\, n_{\text{opp}}$$
  adding $\gamma \log p_{\text{own}}$ on Q3 (from the 20–40 fresh samples). Compare $k_R$ on Q4 across private re-checks, votes-only debates, and full-text debates. Check detailed balance on Q3 for matched-popularity pairs ($|p_x - p_y| < 0.05$): is $P(\text{wrong}\to\text{right}) / P(\text{right}\to\text{wrong})$ larger due to lower leaving rate or higher entering rate?
- Prediction if the idea is true, with a rough number: $k_R \approx +0.3\text{ to }+0.6$ (roughly 5–10 percentage points higher staying probability at equal peer count), and the gap is larger in full-text debate than in votes-only or private re-checks.
- Result that would kill it: $k_R$ within $[-0.1, +0.1]$ once $p_{\text{own}}$ and peer counts are matched, and no detailed-balance gap between right and wrong leaving rates.
- Most likely boring explanation, and how to rule it out: Right answers are more popular, and popular answers look stickier. Rule it out by restricting to matched-$p_i$ bins on Q3 and close top-2 splits.

### Response to a push beats votes
- Question: Two options with the same popularity can sit in very different landscapes — a deep, stiff basin versus a shallow, fragile trap. Does resistance to a controlled push identify the right answer?
- Why it could matter: Every test so far inspects the unperturbed state. Fluctuation-response says the *curvature* (susceptibility) carries information invisible to the mean vote — and you already ran two perturbation experiments.
- Test with the data above (exact comparison, formula or statistic):
  1. On Q3 (20 changed prompts × 2 runs of 4 first votes), compute each option's prompt susceptibility ratio:
     $$F_i = \frac{\text{Var}_{\text{between prompts}}(\hat p_{i,m})}{\text{Var}_{\text{run 1 vs. run 2, same prompt}}(\hat p_{i,m,r})}$$
     Because both variances share the same Pitman-Yor correlation and sample size, $F_i = 1$ if prompts do nothing.
  2. On code reviews, compute the pinning shift $\chi = \bar s_{\text{normal}} - \bar s_{\text{pinned}}$ caused by the always-reject reviewer, and regress static-analyser labels on $\bar s_{\text{normal}}$ and $\chi$.
- Prediction if the idea is true, with a rough number: Among close top-2 contenders ($|\bar p_1 - \bar p_2| \le 0.15$), the right option is stiffer ($F_{\text{right}} \approx 1.2$ vs. $F_{\text{wrong}} \approx 1.6$), adding 2–4 accuracy points over picking $\bar p_i$; buggy code drops 0.3–0.6 points more than clean code under the rejector at matched normal score.
- Result that would kill it: $|F_{\text{right}} - F_{\text{wrong}}| < 0.1$ on Q3, and $|\chi_{\text{buggy}} - \chi_{\text{clean}}| < 0.15$ on code reviews.
- Most likely boring explanation, and how to rule it out: Easier questions make right answers look stiffer, or ceiling effects compress variance. Rule it out by comparing the top-2 options *within the same question* for close pairs only.

Best bet: Response to a push beats votes because it directly measures a property invisible to unperturbed votes and tests the exact same physics on both Q3 prompts and the pinned-reviewer code panels.
