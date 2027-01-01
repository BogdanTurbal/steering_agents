### Debate just rounds to the model's favorite
- Question: Does debate do more than round a noisy 4-vote split to the model's favorite single-sample answer, with protocols splitting only on near-ties?
- Why it could matter: Questions the assumption that round 1's +4.3 pp gain comes from arguments; explains invisible peers getting weight 0.41 and 11 protocols not beating debate (28.6% vs 30.3%).
- Test with the data above: On Q3, compute each option's rate p(a) from the 20–40 independent answers. Compare argmax p(a) accuracy to round-5 debate (32.8%) and all 10 protocols; run McNemar on discordant questions. Measure pairwise protocol agreement across bins of gap p(a1) − p(a2).
- Prediction if the idea is true, with a rough number: Argmax p(a) ties or beats debate (32–35%). Debate flips away from argmax p(a) are right under 45% of the time. Agreement exceeds 80% for gap > 0.25 and drops near 45–50% below 0.08.
- Result that would kill it: Debate beats argmax p(a) by >4 pp, wins >55% of flips, or shows flat agreement across gap bins.
- Most likely boring explanation, and how to rule it out: Noise in 20–40 samples creates fake flips. Split the samples in half: one picks argmax, the other estimates the gap.

### Prompt-stable answers beat fragile popular traps
- Question: At equal popularity, is an option that holds steady across Q3's ~20 changed first-round prompts more likely to be right than one that swings with wording?
- Why it could matter: Wrong popular answers often come from shallow cues (wording traps, keyword matches, letter habits). Real knowledge survives rewording, giving signal votes miss.
- Test with the data above: On Q3 (20 prompts × 2 runs), compute each option's mean rate m(a), between-prompt variance V_b, and within-prompt variance V_w across repeated runs. Set sensitivity S(a) = max(0, V_b − V_w). Fit a conditional logit predicting correctness from m(a), S(a), letter A–J, and option length; check leave-one-question-out accuracy vs m(a) alone.
- Prediction if the idea is true, with a rough number: Higher S(a) hurts correctness at fixed m(a) (odds ratio ~0.65–0.85 per SD). Scoring m(a) − c·S(a) gains +2 to +4 pp over popularity votes.
- Result that would kill it: Odds ratio stays in 0.95–1.05 with tight intervals, or V_b ≈ V_w (prompts add no variance beyond sampling noise).
- Most likely boring explanation, and how to rule it out: Some prompts are globally weaker. Subtract each prompt's average accuracy across all 200 questions before computing V_b.

### Slot order and copied phrases fake the debate pull
- Question: Is a debate's "hidden pull" actually caused by which peer sat first or last in the prompt and how closely others copied its wording?
- Why it could matter: A shared cross-protocol pull failed (87% vs 60%). Primacy, recency, and token copying drive momentum inside transformers—invisible to embeddings—explaining why text loosens own-answer grip without aiding truth.
- Test with the data above: On Q4 round 1→2 (full debate vs votes-only), split peer weight into J_first, J_middle, and J_last inside softmax(k·own + J·peers + pull). Add rare 3-gram overlap (stripped of question and option words) with each peer's prior text. Check whether blind pairwise winners follow A/B slot order or token count over correctness.
- Prediction if the idea is true, with a rough number: J_first or J_last beats J_middle by 20–40% (~1.5 vs ~1.1 logits); 3-gram copying adds +0.3 to +0.6 logits. Together they cut pull variance by 20–40%.
- Result that would kill it: Slot weights match within ±0.1 logits, stripped 3-gram overlap adds zero, and pull variance drops <5%.
- Most likely boring explanation, and how to rule it out: Switching answers forces reuse of that option's terms. Strip all question and option words, measure overlap against prior-round text, and compare to votes-only debate.

Best bet: Prompt-stable answers beat fragile popular traps because it directly attacks the wall—separating real knowledge from shallow cues—using Q3's existing prompt variations.
