# 34. Three ways past plain debate: free tests first

**Date:** 2026-12-31. **Status:** done. **Cost:** $0.216 on OpenRouter. **Folder:** `experiments/beyond34_20261231/`.

## Why
Debate can only choose between answers that somebody proposed. When all 4 agents agree on a wrong answer, it does nothing. Three ideas are checked on saved data before asking for money.

## Plan (fixed before results)
**A. Show who is firm.** Agents would see who kept their answer when re-checking alone. Data: 528 Qwen4 split questions with a private re-check and a debate.
- Worth paying if a rule that uses firmness picks the right answer more often than debate on the same questions, or if firmness tells right from wrong among answers with equal votes.

**B. Forced doubt.** When all agree, someone must argue for another answer. Data: Bohdan's saved protocol runs on Qwen3.8 (200 questions, 2 runs each), some of which do this already.
- Worth paying if, on questions where all 4 agreed at the start, a protocol repairs more answers than it breaks (range above zero).

**C. Look it up.** Agents get textbook passages. **A different setup:** it tests agents with a tool, so it is compared with "same agents, unrelated passages", and never presented as a better debate. Data: 18 public medical textbooks ([MedRAG/textbooks](https://huggingface.co/datasets/MedRAG/textbooks)), local keyword search, no AI model.
- Worth paying if, on questions where all 4 agents agree on a wrong answer, the search supports the right answer over the chosen one clearly more often than half of the time; and on unanimous right answers it rarely favours another option.

## Results of the free tests

**A. Firmness: missed the bar.** 511 finished Qwen4 split debates (`firm.py`, `firm2.py`).

| Rule | Right | Minus debate |
|---|---|---|
| First vote | 0.341 | -0.050 [-0.078, -0.023] |
| Only firm agents vote | 0.351 | -0.040 [-0.066, -0.015] |
| Vote of the re-checks | 0.374 | -0.017 [-0.043, +0.008] |
| Firm votes count double | 0.338 | -0.053 [-0.080, -0.028] |
| **Debate** | **0.391** | |

With equal votes, the right answer is not firmer than the wrong one: +0.017 [-0.084, +0.113], 87 questions. One exception, found after looking: a firm lone agent against three with at least one waverer is right in 0.48 of 58 cases, debate in 0.33 (+0.155 [0.000, 0.310]). It comes from one of three question batches, so it is only a hint. This does not test what agents do when they are shown firmness.

**B. Forced doubt: missed the bar.** 20 saved protocol runs on Qwen3.8, only panels that all agreed at the start (`doubt.py`).
- All together: repaired 114 of 2,160 wrong panels (5.3%), broke 137 of 2,270 right ones (6.0%). Net -0.005 [-0.025, +0.016]. No single run has a range above zero.
- Best known example of forced doubt, the Dissent Hearing: repaired 9 of 106, broke 15 of 109.
- When 4 agents agree on a wrong answer, the right one does not appear at all in the model's other 20-40 answers in 73% of cases, and is the runner-up in only 21%.
- On ordinary questions, where about 93% of agreed panels are right, the same rates would cost about 5 points. That is a calculation, not a test.

**C. Look it up: missed the bar.** 125,847 passages from 18 textbooks (`look.py`, `look2.py`). How often the search favours the right answer over the wrong one that all 4 agents chose (0.5 = no help):

| Search | Our benchmark | MedQA |
|---|---|---|
| Keywords, best of 3 ways to score | 0.466 [0.412, 0.518], 250 questions | 0.417 [0.250, 0.583], 18 |
| Keywords, repeated after experiment 32 (best of 3) | | 0.400 [0.291, 0.518], 55 |
| By meaning, better of 2 ways to score | 0.436 [0.345, 0.527], 110 | 0.500 [0.278, 0.722], 18 |

The search prefers the same tempting wrong answers as the agents. **Limit:** this measures how well a text matches an answer, not whether an agent can read it and change its mind.

## Small paid tests, planned before their results
The free results for A and C missed their bars. But those checks were indirect: they never showed firmness to an agent, and never let an agent read the passages. Both direct tests cost less than 15 cents with Gemma 4 26B, so they are worth running anyway (each has a hard stop at $0.15). Script: `paid34.py`, analysis: `analyze34.py`.

**C1. Look it up.** Questions where all 4 first answers agreed: up to 80 wrong + 80 right ordinary questions (MedQA), and up to 45 wrong + 35 right of ours. Each is answered twice with 6 related passages and twice with 6 passages found for another question. Passages come from keyword search, without knowing the right answer.
- Works if related passages beat unrelated ones on the wrong-agreed questions (range above zero) **and** the net effect over all agreed questions, weighted by how common right and wrong ones are, is above zero.

**A1. Show who is firm.** Every Gemma split gets a private re-check. Splits with both firm and wavering agents are debated again from the same first answers; in the first debate round each peer answer says if its author kept it when asked again alone.
- Works if this ends right more often than the plain debates already run on the same questions (range above zero).

**B** gets no paid test: it was already tested directly, on 20 saved runs.

## Results of the paid tests

**C1. Look it up: failed.** 206 questions, 824 answers, $0.094.

| Agreed panel was | Right with related passages | With unrelated ones | Difference |
|---|---|---|---|
| MedQA, wrong (55) | 0.200 | 0.100 | **+0.100 [0.018, 0.191]** |
| MedQA, right (80) | 0.944 | 0.950 | -0.006 [-0.050, 0.037] |
| Ours, wrong (40) | 0.037 | 0.013 | +0.025 [-0.025, 0.075] |
| Ours, right (31) | 0.758 | 0.903 | **-0.145 [-0.290, -0.032]** |

Weighted by how common right and wrong panels are: -0.001 [-0.043, 0.042] on MedQA, -0.049 [-0.113, 0.007] on ours. Facts do repair some shared mistakes on ordinary questions, but only 5% of agreed panels there are wrong. On our benchmark, passages mislead more than they help.
**Limit:** simple keyword search in general textbooks, 2 to 6 passages. Our questions are specialist ones; better sources could do better.

**A1. Show who is firm: failed.** 254 splits re-checked, $0.121 with the debates. Only 55 splits had both firm and wavering agents.
- Shown 0.709, plain debate 0.673: +0.036 [-0.036, 0.109]. Not confirmed; the test could only see large effects.
- Votes built on the re-check are worse than debate again: -0.062 [-0.111, -0.016], firm only -0.084 [-0.130, -0.038].
- With equal votes the right answer is again not firmer: +0.016 [-0.056, 0.087].
- A lone firm agent facing three with a waverer did well again: followed up in note 35.
