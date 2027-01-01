# 37. A stronger model as referee

**Date:** 2027-01-01. **Status:** done. **Cost:** $0.104 (limit $0.15). **Scripts:** `experiments/beyond34_20261231/referee.py`, `ref_an.py`.

**Question:** is the wall about small models that cannot recognise the right answer, or about the benchmark?

**Setup.** DeepSeek V4.1 Flash 1214, the most used DeepSeek model on OpenRouter, reasoning on. The 94 questions of our benchmark that Gemma and Qwen4 (4 agents each) both answered.
- **Alone:** DeepSeek sees the question and all options. All 94.
- **Referee:** it sees the question and only the different answers the 8 agents proposed, shuffled, without votes or reasons. The 68 questions where the 8 do not all agree. Where all 8 agree, their answer is kept.

6 of 162 calls never gave an answer: they ran out of their 8,000 tokens, most of them twice. Main numbers use the 89 questions with both answers.

## Findings

| Same 89 questions | Right |
|---|---|
| Vote of all 8 | 0.369 |
| DeepSeek alone | 0.461 |
| Panel + referee | 0.483 |

- Referee against the vote of 8: **+0.114 [0.052, 0.182]**. Counting every missing answer as wrong, all 94 questions: +0.124 [0.064, 0.191].
- Somebody has the right answer (39 questions): the referee picks it 74% of the time, the vote 48%, a blind pick 42%.
- **Against real debate the gain is not confirmed:** Qwen4 debate 0.440 against 0.476 (+0.036 [-0.048, 0.119], 84 questions); Gemma debate 0.438 against 0.483 (+0.045 [-0.011, 0.112], 89 questions).
- **Against DeepSeek alone it is not confirmed either:** +0.022 [-0.067, 0.112].
- **All 8 agree and the key says they are wrong (12 questions):** DeepSeek alone, without seeing their answer, gives the same "wrong" answer on 10. Blind guessing among 10 options would match about once.

Those 10 questions: Text-1135, 1456, 2006, 2117, 2170, 2381, 242, 305, 559, 765.

## What it means
- Recognising the right answer is partly a limit of the small models: a stronger model does it better than their vote.
- On those 10 questions three model families agree against the key. Either the key is wrong or all three share the mistake. Only a clinician can tell.

**Limits:** 94 questions, one answer per question. DeepSeek may have seen this public benchmark in training. The 8-agent vote and the 4-agent debates use different panels.
