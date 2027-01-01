# 39. Same model, longer thinking: small trial

**Date:** 2027-01-01. **Status:** done. **Cost:** $0.057 (limit $0.15). **Scripts:** `experiments/beyond34_20261231/think39.py`, `think39_an.py`.

## Why
In note 38 DeepSeek beat debate, but that brings in a bigger model's knowledge. It also thinks much longer than our Qwen4 agents, which run on low effort. This keeps the model the same and changes only the thinking effort.

## Plan, written before the run
40 random questions out of the 684 of note 38. Qwen4, same provider and sampling settings as the saved debates, same two prompts as DeepSeek:
- **alone** (all options) and **referee** (only the proposed answers, no votes), each with **low** and **high** effort. Up to 16,000 tokens.

This is a trial. It measures the price, the real thinking length and the share of cut-off answers. Accuracy on 40 questions can only show very large differences, so it decides nothing about which method is best.

## Results
All 160 answers arrived, none cut off.

| 40 questions | Right | Output tokens, average | Price per call |
|---|---|---|---|
| Debate (saved) | 0.463 | | |
| First vote (saved) | 0.450 | | |
| Qwen4 alone, low effort | 0.325 | 1,419 | 0.026 cents |
| Qwen4 alone, high effort | 0.400 | 2,627 | 0.048 cents |
| Qwen4 referee, low effort | 0.350 | 971 | 0.018 cents |
| Qwen4 referee, high effort | 0.350 | 2,815 | 0.051 cents |
| DeepSeek alone / referee (saved, note 38) | 0.425 / 0.375 | | |

- High effort means two to three times more output.
- High minus low effort: alone +0.075 [-0.075, 0.225], referee 0.000 [-0.125, 0.125].
- High-effort referee minus debate: -0.113 [-0.212, -0.025]. High effort alone minus debate: -0.062 [-0.200, 0.075].

**No sign that longer thinking lets Qwen4 beat debate.** Do not read more into it: on these 40 questions DeepSeek is also below debate, while on 630 it is 8 points above. So this sample favours debate by chance.

**Full test:** both high-effort arms on all 684 questions would cost about $0.68. Not run.
