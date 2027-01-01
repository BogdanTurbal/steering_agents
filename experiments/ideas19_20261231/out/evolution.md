### Truth selection or prior drift?
- Question: Is the 0.60–0.64 weight on the right answer real selection for truth, or neutral drift toward fresh-sample popularity (mutation bias)?
- Why it could matter: Q4 never controlled for popularity—even invisible peers had weight 0.41, revealing a shared prior. If debate only reduces sampling noise around the single-shot mode, no protocol can beat votes because there is no extra truth signal.
- Test with the data above (exact comparison, formula or statistic): On Q3 (20–40 fresh samples), fit `logit P(switch to y) = k*own + J*peers(y) + a*log(p_fresh(y)) + b*I(y right)` across debate and all 10 protocols. Compare round-5 accuracy to the fresh-sample mode on the same splits, and check accuracy change on trap splits (`p_fresh(right) < max p_fresh`).
- Prediction if the idea is true, with a rough number: Adding `log(p_fresh)` drops `b` into `[-0.1, 0.1]`. Round-5 debate stays within ±2 points of the fresh-sample mode, and trap splits *lose* 3–8 points from round 0 to round 5.
- Result that would kill it: `b >= 0.3` (interval above zero) after controlling for `log(p_fresh)`, or debate beats the fresh-sample mode by >=4 points.
- Most likely boring explanation, and how to rule it out: Noise in 20–40 fresh samples attenuates `a`, leaking popularity into `b`. Use split-half fresh samples to estimate unattenuated `b`.

### Are mutations fitter than copies?
- Question: When an agent picks an option absent from all round-0 answers (a mutation), is it right more often than a copied peer—and do peers suppress mutations?
- Why it could matter: About 35% of Q4 splits omit the right answer at round 0, so copying cannot reach it. Overriding both `own` and peer pressure without backing may require a strong signal that voting wipes out.
- Test with the data above (exact comparison, formula or statistic): Split Q4 moves into *stay*, *copy* (in round 0), and *mutate* (absent from round 0). Compare `P(right | mutate)` to `P(right | copy)` and unpicked chance (~5% overall; ~14% when round 0 misses truth). Compare mutation rates in private re-checks, votes-only debate, and full debate. In Q3, fit `I(right) ~ I(mutate) + log(p_fresh(y))`.
- Prediction if the idea is true, with a rough number: Full debate cuts mutation rate by 30–50% versus private re-checks, yet `P(right | mutate)` beats chance by +8–15 points and stays >=0.3 logits above zero after `log(p_fresh)`.
- Result that would kill it: `P(right | mutate) <= 5%` overall (<=14% when round 0 misses truth), or zero effect after `log(p_fresh)`.
- Most likely boring explanation, and how to rule it out: Mutations occur on weak first guesses or easy questions. Control for `p_fresh(own)` and compare mutants to copies within the same question.

### An Allee threshold at N=4?
- Question: Does conformity crush a lone right answer (1/4) disproportionately hard, instead of truth acting linearly at 1/4, 2/4, and 3/4?
- Why it could matter: Your softmax assumes truth adds the same pull at every frequency. With `N=4` and `J > 1`, an Allee trap suppresses rare correct answers and tips 2-2 splits randomly—explaining why 65% round-0 recall yields 39% accuracy and 10 protocols agree only 60%.
- Test with the data above (exact comparison, formula or statistic): On Q3's ~20 prompts and 2 runs (plus Q4 splits), fit `logit P(fixes) = a + b*c0 + c*log(p_fresh) + d1*I(right,c0=1) + d2*I(right,c0=2) + d3*I(right,c0=3)`. Also compute `E[acc(r5) - acc(r0)]` by split shape (`3-1`, `2-2`, `2-1-1`, `1-1-1-1`).
- Prediction if the idea is true, with a rough number: `d1 <= 0` while `d2, d3 > 0` (`d2 - d1 >= 0.4` logits). Gains peak on `2-2` splits (+6–10 points) and stall or fall when the right answer starts at 1/4 in `3-1` splits.
- Result that would kill it: `d1, d2, d3` agree within ±0.2 logits, or lone right answers in `3-1` splits gain >=5 points.
- Most likely boring explanation, and how to rule it out: Lone right answers sit on harder questions. Add question fixed effects across Q3's prompts and runs where the same right answer varies in `c0`.

Best bet: Truth selection or prior drift? because existing Q3 data immediately tests whether any real error correction exists above the single-shot prior before searching harder for ways to extract it.
