# 23. What the hidden pull belongs to, and does the formula transfer?

**Date:** 2026-12-31. **Status:** done. **Cost:** free, saved data. **Folder:** `experiments/pull23_20261231/` (`pm.py` library, `test_pm.py`, `parts.py`, `source.py`, `source_b.py`, `transfer.py`, `topics.py`).

## The model
Next answer, among the answers now on the table ~ softmax( k x own + c x peers' votes + t x right answer + pull ). Round 1 has its own k and c. The pull is random for each answer and can have four parts: one per **question**, per **debate**, per **round** (these three shared by all agents) and per **agent**. Each size is fitted.

**Check of the method:** planted sizes come back when simulated (error up to about 0.3; part of the round pull is read as debate pull). A round pull is found falsely in 1 of 6 simulated sets for each model, at 0.38 and 0.15.

## 1. Which parts are real?
Qwen3.8, 454 debates on 182 questions, 139 of them debated more than once:

| Part of the pull | Size |
|---|---|
| **Question** (same in every debate on it) | **1.25 +- 0.06** |
| **Round** (new each round) | **0.79 +- 0.13** |
| Debate | 0.11 +- 0.09 |
| Agent | 0.00 +- 0.12 |

- Adding the round part improves held-out prediction: Qwen3.8 +0.0094 [0.0039, 0.0152], Qwen4 +0.0039 [0.0012, 0.0069].
- Debate and agent parts add nothing. Agents of the same model have no lasting private taste for an answer on a question.
- **Correction of note 22:** with more exact fitting the round part is about 30% of the pull (Qwen3.8 28-30%, Qwen4 27-43% depending on the settings), not half.

## 2. Do written reasons carry the pull?
Qwen4, same 155 questions and first answers, with and without peers' reasons (own reason visible in both):

| | With reasons | Peers' reasons hidden | Difference |
|---|---|---|---|
| **Question pull** | 1.14 | 0.60 | **+0.57 [0.33, 0.79]** |
| Round pull | 0.34 | 0.00 | +0.13 [-0.36, 0.56], unclear |
| Weight of own answer, later rounds | 0.87 | 1.95 | -1.11 [-1.36, -0.83] |
| Weight of a peer's vote, later rounds | 0.94 | 1.06 | -0.15 [-0.39, 0.12] |

**Peers' reasons roughly double the question's pull and halve stubbornness. They do not change the weight of a vote.** The source of the round part stays open.

## 3. Transfer to 5 agents
The formula was fitted on 4-agent Qwen3.8 debates and applied **unchanged** to a separate run with 5 agents: 53 split questions, none of them used in the fit.

| | Error | Simulated momentum (real 0.52 [0.35, 0.88]) |
|---|---|---|
| No pull | 0.5547 | -0.01 |
| Question pull | 0.4926 | 0.66 |
| **Question + round pull** | **0.4815** | **0.47** |
| Fitted on the 5-agent debates themselves, held out | 0.4944 | |

Better than no pull by +0.073 [0.023, 0.136]. Answers changed per round: real 39, 15, 11, 6, 2%; predicted 41, 16, 5, 2, 1%. **It predicts too few changes from round 3 on.** Ends unanimous: real 96%, predicted 99%.

## Limits
- One topic (medicine). The saved debates on politics and religion have only 4 and 7 split questions, too few to test.
- 53 questions in the transfer test, same model family and prompt style.

**Important limit, added later:** MedXpertQA was filtered with AI models. Questions that a basic model answered correctly 4 times out of 4 were removed, and questions all models got wrong were kept ([paper](https://arxiv.org/pdf/2501.18362)). So confident wrong answers are over-represented here. The wall may be much weaker on ordinary questions. Note 30 tests this.
