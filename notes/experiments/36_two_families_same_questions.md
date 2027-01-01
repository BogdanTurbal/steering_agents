# 36. Two model families on the same questions

**Date:** 2026-12-31. **Status:** done. **Cost:** free, saved answers. **Script:** `experiments/beyond34_20261231/twofam.py`.

**Question:** does a second model family bring the missing information? Full panels of 4 from Gemma and from Qwen4 on the same 94 questions of our benchmark. First answers only, no debate.

- Vote right: Gemma 0.372, Qwen4 0.386, 2+2 mix 0.372 (-0.013 [-0.069, 0.048] against Qwen4), all 8 together 0.355 (-0.031 [-0.092, 0.027]).
- **All 8 agents from both families agree on 26 questions, and are right on only 54%.**
- On the other 68 questions, somebody is right on 60-67%, but each panel's vote is right on only 19-40%.

So mixing the votes of these two does not help. Two problems remain: choosing the right answer when somebody has it, and questions where both families share the mistake or the answer key is wrong. Our data cannot separate the last two.

**Limits:** 94 questions, two small models.
