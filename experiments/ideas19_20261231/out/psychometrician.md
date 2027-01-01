### Bad keys hiding real pull
- Question: Are unanimous errors (4/4 right only 50%) partly bad or double-right keys, pulling the right-answer weight (+0.60) toward zero?
- Why it could matter: Questions the clean-key assumption. If 15–25% of items have flawed keys, every protocol is penalized for finding better answers.
- Test with the data above: On Q3, compute top-option share `p_max` across 20–40 fresh samples and plot `P(top = key)` across bins (0.4–0.6, 0.6–0.8, 0.8–1.0). For wrong items with `p_max >= 0.8`, measure cross-prompt stability, key–top cosine similarity (0.6B embeddings), and negative stems ("except/least"). On Q4, refit round-1 right-answer weight dropping items blind judges reject. Compare the high-`p_max` tail with code-review panels.
- Prediction if the idea is true, with a rough number: Accuracy stalls at 0.55–0.70 above `p_max = 0.8`, and Q4's right-answer weight rises from +0.60 to ~+1.0 on clean splits.
- Result that would kill it: Accuracy passes 0.90 above `p_max = 0.85`; wrong items match clean ones on similarity and stems.
- Most likely boring explanation, and how to rule it out: Shared model misconception. Rule it out via near-synonym key–rival pairs, negative stems, and verifying the flat tail disappears on static-analyser labels.

### Twin distractors split the vote
- Question: Do effective option count and near-duplicate distractors drive the 60% protocol disagreement and the illusory per-debate "hidden pull"?
- Why it could matter: Similar options split first votes, letting a lone option look popular. Different protocols then collapse ties differently, causing low agreement with equal accuracy.
- Test with the data above: On Q3's 20–40 fresh samples, compute effective choices `K_eff = exp(-sum(p_o * log p_o))`. Embed all 10 options (0.6B model) to get top-2 similarity `s_12` and each option's nearest rival `s_max(o)`. Regress pairwise protocol agreement on `K_eff` and `s_12` controlling for `p(key)`. Compare a family-pooled vote (merge options with similarity > `t`, pick top group, then top member) against raw majority. Test whether length ratio or `s_max(o)` predicts correctness beyond `p_o`.
- Prediction if the idea is true, with a rough number: Protocol agreement falls from ~75–85% (`K_eff <= 2.2`) to ~40–50% (`K_eff >= 3.5` or high `s_12`); pooled voting gains +2–4 points on high-`s_12` splits.
- Result that would kill it: Agreement stays near 60% across `K_eff` and `s_12` at fixed `p(key)`, and pooling never beats raw majority.
- Most likely boring explanation, and how to rule it out: High `K_eff` just reflects harder items. Rule it out by matching items inside narrow `p(key)` bands (0.20–0.35) while varying `K_eff` and `s_12`.

### Cancelled gains across item types
- Question: Do arguments and debate help on reasoning items while hurting on recall or trick items, cancelling out to "no effect" overall?
- Why it could matter: Global averages hide opposite signs. If some items flip right-to-wrong under debate, that explains neutral arguments and the 11-protocol vote drop (28.6% vs. 30.3%).
- Test with the data above: On Q3, score each of the 20 prompts by its leave-one-out accuracy `theta_m` on the other 199 items. On Run 1, fit `logit P(correct) = b_i + a_i * theta_m` per item for discrimination `a_i`. On Run 2, compare debate gain (`R5 - R0`) across `a_i` tertiles, medical task, question type, and body system. On Q4, refit vote-only vs. full-debate models with an `arguments * question_type` interaction.
- Prediction if the idea is true, with a rough number: Top-`a_i` or reasoning tasks gain +8–15 points (argument pull +0.3–0.6); negative-`a_i` or recall tasks lose 3–8 points.
- Result that would kill it: Gains stay within 2–3 points (~0.1 logit) of the average across all tasks, types, systems, and Run-1 `a_i` tertiles.
- Most likely boring explanation, and how to rule it out: Baseline difficulty or noise in `a_i`. Rule it out by fitting `a_i` on Run 1, testing on Run 2, controlling for `p(key)`, and checking task agreement across Q3 and Q4.

Best bet: Bad keys hiding real pull because unanimous agreement being right only 50% is an extreme anomaly that, if caused by flawed keys, contaminates every metric and masks the real pull.
