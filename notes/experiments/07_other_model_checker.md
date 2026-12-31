# 07. A different model as the checker

**Date:** 2026-12-30. **Status:** done. **Cost:** $0 (free endpoint). **Code:** `scripts/openrouter/checks07.py`. **Data:** `experiments/checks07_20261230/`.

## Why
In experiment 06, changing Qwen4's prompt did not help it choose between a firm lone agent and the majority. A different model may make different mistakes.

## Plan (fixed before the run)
- The same 131 questions, and the same plain blind comparison prompt. Nemotron 3 Ultra (free) chooses, once in each order: 262 requests.
- Measure and bar as in experiment 06: beat Qwen4's plain comparison (57.7% per call) by 5 points or more to move on. A pass needs a fresh test and the user's approval.
- This is the third check tried on the same questions, so a narrow pass may be luck.
- Nemotron runs at its default reasoning settings and is a much larger model, so a gain would not show whether being different or being stronger caused it.

## Results
262 answers, $0, 7 unreadable (counted as half).

| Checker | One call is right | When lone right (73) | When majority right (58) |
|---|---|---|---|
| Qwen4, plain (saved) | 57.7% | 49.8% | 67.6% |
| Nemotron 3 Ultra | 54.4% | 55.1% | 53.4% |

- **Does not pass:** -3.3 points [-11.4, +4.5] against Qwen4.
- Nemotron gave the same answer in both orders on 92 questions and was right on 57.6% of them.
- Where at least 5 of Qwen4's 8 checks sided with that answer (60 questions), it was right on 63.3%. On the other 22 both models chose against the answer key.

## Meaning of experiments 06 and 07
Two new prompts and a much larger model all score 54-60% on these questions, where always siding with the lone agent scores 55.7%. Our reading, not proven: these cases need information the models do not have, or some keys are wrong. More rewording of the check is unlikely to help much.

## Options next
1. Have a clinician review the 22 questions where both models disagree with the key.
2. Give the checker outside information (a medical reference). This needs a source and is a new setup, so estimate cost and ask first.
