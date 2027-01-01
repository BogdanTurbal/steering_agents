### Hedged rejections of unchosen options
- Question: When an agent rejects an option it did not pick, does hedging reveal belief that it is right?
- Why it could matter: Questions the assumption that an agent's belief sits in its vote or one pooled embedding. One text mixes praise for its pick with dismissals of nine others. With the right answer in Q4 round-0 votes ~65% of the time, agents may hedge when rejecting it.
- Test with the data above (exact comparison, formula or statistic): On Q4 round-0 splits, for each option x, scan non-voters of x. Count hard ("ruled out", "contradicts", "impossible") and hedged ("less likely", "could also", "although") rejections. Set H=soft/(soft+hard), M=soft+hard. Fit logit P(x right) ~ votes+M+H; compare argmax accuracy to votes.
- Prediction if the idea is true, with a rough number: At equal votes, H>0.5 options are right 6–10 points more often than H=0, lifting Q4 split accuracy 2–3 points.
- Result that would kill it: H's 95% interval spans 0, or gain is under 1 point.
- Most likely boring explanation, and how to rule it out: Plausible runner-ups get softer rejections. Control for votes, M, and blind pairwise win rate; H must beat M alone.

### Rebuttal versus silent switching
- Question: When agents switch in debate, do they refute their old reason or silently drop it—and does accuracy differ?
- Why it could matter: Questions the claim that arguments only loosen own-answer grip (-0.83) without pulling toward truth. That near-zero average may hide cancelling forces: explicit contradiction resolution pulling toward truth, and silent copying pulling toward a wrong majority.
- Test with the data above (exact comparison, formula or statistic): On Q4 round-0 to round-1 switches, label "rebuttal" if round-1 text names the old option with a correction cue ("wrong", "fails", "contradicts", "wait"), else "silent". Compute copy=cos(r1,peer)-cos(r1,r0) with 0.6B embeddings. Compare P(r1 right | r0 wrong) across labels; regress (debate minus votes-only) accuracy on rebuttal share.
- Prediction if the idea is true, with a rough number: Rebuttals hit the right answer 8–12 points more often than silent switches. Debate beats votes-only by 4–8 points on rebuttal-heavy splits and trails 2–5 on silent-heavy ones.
- Result that would kill it: Rebuttal-minus-silent gap is under 3 points (interval spans 0), or matches private re-checks.
- Most likely boring explanation, and how to rule it out: Longer switches mention old options; spotting truth triggers correction words. Control for token count, compare against private re-checks (no peer text), and check votes-only reasoning if saved.

### Dropped stem constraints
- Question: Do wrong majorities skip negations, numbers, or exceptions from the stem—and do blind judges miss those drops too?
- Why it could matter: A 0.6B embedding blurs tiny flips ("no", "except", "48 hours"). Popular wrong answers fit most clues while dropping one hard constraint, explaining 50% accuracy on unanimous first answers and why extra protocols miss truth.
- Test with the data above (exact comparison, formula or statistic): Extract stem constraints (numbers/units, timeframes, "no", "not", "without", "denies", "except"). In Q4 round-0 texts, let cov be the share cited. Set gap = mean cov(option voters) - mean cov(rivals). Fit logit P(option right) ~ votes+gap; check P(judge picks higher-cov).
- Prediction if the idea is true, with a rough number: On tied or 3-vs-1 splits, higher-gap options win 6–10 points more often than votes predict; blind judges pick higher-cov under 55%.
- Result that would kill it: gap's 95% interval spans 0 after token-count control, matching ordinary nouns.
- Most likely boring explanation, and how to rule it out: Longer answers echo more stem words. Control for token count and use ordinary stem nouns as a placebo; the gap must sit on negations and numbers.

Best bet: Dropped stem constraints because it is the cleanest test of a blind spot in both votes and 0.6B embeddings, and checks whether unanimous errors and blind judges miss the same hard facts.
