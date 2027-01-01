# 38. Referee against debate on 684 new split questions

**Date:** 2027-01-01. **Status:** done. **Cost:** $0.932 (limit $1). **Scripts:** `experiments/beyond34_20261231/referee2.py`, `ref2_an.py`.

## Plan, written before the run
All questions of our benchmark where the first answers of 4 Qwen4 agents disagreed, the plain debate is already saved, and DeepSeek has not seen the question in note 37. DeepSeek V4.1 Flash 1214 answers each twice, same prompts as note 37: as referee (only the proposed answers, shuffled, no votes) and alone (all options). A call that runs out of its 8,000 tokens is repeated once.

- **Main question:** is referee minus debate above zero (95% interval)? Ties in a final vote count as a share.
- **Second question:** is referee minus DeepSeek alone above zero? If not, the panel adds nothing to DeepSeek.
- Missing answers: main numbers use questions with both answers; a worst case counts them as wrong.

## Results
61 of 1,368 answers are missing after two tries (15 referee, 46 alone): the model ran out of its 8,000 tokens. They are harder questions (debate scores lower there), so both counts are shown.

| Right | 630 questions with both answers | All 684, missing = wrong |
|---|---|---|
| First vote | 0.342 | 0.332 |
| One debate round | 0.383 | 0.374 |
| **Debate** | **0.395** | **0.385** |
| **DeepSeek alone** | **0.481** | **0.446** |
| **Panel + referee** | **0.479** | **0.461** |
| Referee minus debate | **+0.084 [0.047, 0.124]** | **+0.075 [0.039, 0.113]** |
| Referee minus DeepSeek alone | -0.002 [-0.038, 0.035] | +0.015 [-0.020, 0.050] |
| DeepSeek alone minus debate | +0.086 [0.044, 0.128] | +0.061 [0.022, 0.102] |

**By the plan:**
1. **The referee beats debate. Confirmed**, also in the worst case and when only finished debates count (+0.076 [0.038, 0.115], 617 questions). Recounted with separate code.
2. **The panel adds nothing overall to DeepSeek alone.** The gain comes from the stronger model.

Looked at after the results:

| | n | Debate | DeepSeek alone | Referee |
|---|---|---|---|---|
| Somebody proposed the right answer | 424 | 0.583 | 0.644 | **0.712** |
| Nobody did | 206 | 0.010 | **0.146** | 0 |
| 3-1, the lone agent is right | 130 | 0.196 | 0.554 | **0.692** |
| 3-1, the majority is right | 160 | **0.956** | 0.756 | 0.775 |

- The short list helps when the right answer is on it (+0.068 [0.021, 0.118] over DeepSeek alone) and costs as much when it is not. The two cancel.
- The referee saves many lone right agents and loses more right majorities than debate. There are enough of the first to win overall.
- DeepSeek's two answers and the finished debate all agree on 275 questions. They are right by the key on only 57.5%.

**Price per split question:** DeepSeek alone about 0.08 cents, referee 0.05 plus the four first answers (about 0.09), debate about 0.20 plus the same first answers.

**Limits:** one strong model, one benchmark, split questions only. DeepSeek may have seen the benchmark in training; this was not checked. It reasons much longer than the Qwen4 agents, so "stronger" mixes model and effort. The saved debates are from earlier days and prompts ask for the answer in different formats.

**Next idea:** tell the referee it may also pick an option that nobody proposed. This could keep both advantages. Not run.
