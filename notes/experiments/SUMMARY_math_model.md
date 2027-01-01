# Summary: the math of our debates (notes 17-31)

State on 2026-12-31. Plain-language overview; numbers and limits are in the notes.

## The formula
An agent's next answer is one of the answers on the table. Each gets a score:

**score = k x (it is my answer) + c x (peers who hold it) + push (if it is right) + pull**

- **Pull:** a hidden preference that all agents share. Most of it belongs to the question; about 30% is new each round.
- **Popularity** (how often the model gives the answer alone) can be added and helps.
- **Slips:** 0.16% chance per agent and round to leave a unanimous vote.

## What we know
| Finding | Evidence | Note |
|---|---|---|
| The formula works without refitting | 5 agents instead of 4; 21 debate set-ups; Gemma; ordinary questions | 23, 24, 31 |
| Nothing simple is missing | 17 extra terms, best gain 0.3% | 26 |
| Prompts do not change the pull | 85-100% shared between set-ups | 25 |
| An agent's own written reason carries momentum | 156 new answers, +17 points [6, 28] | 21 |
| Debate beats voting on splits | +5 points (Qwen), +12 and +19 (Gemma) | 30 |
| Voting among copies of one model gives almost nothing | Three models, two question sets | 27, 30 |
| "All agree but wrong" is mostly our benchmark | Right 93% on ordinary questions, 44% on ours | 30 |

## What we got wrong on the way
- "The pull is constant" (note 18) -> part of it is new each round (22). First estimate of that part, half, was too high (23).
- "Agents mainly defend their own answer" (after 21) -> rejected (22).
- "Debate cannot beat the wall" (25, 27) -> holds for one model on one filtered benchmark (30).

## What the formula cannot do
- Say which answer is right.
- Rank debate set-ups by accuracy.
- Predict momentum exactly: too high in many set-ups. Late changes are too few.

## Where free tests end
The formula has no simple gap left to close with saved data, and almost all saved debates use one benchmark filtered to keep questions AI gets wrong. The open questions need new debates on other questions: `PAID_IDEAS.md`.

## Update after notes 32-34
- **Debate on ordinary questions gains less than first seen:** 7 points on splits in 973 new questions [0, 14], not 19; about 1 point over all questions.
- **Against the early formulas** (note 33): the current formula beats 1.39 x firm supporters by about 6% and the report's model by 4 to 11%, thanks to the pull. Adding firmness to the current one lowers the error by another 6%.
- **Past debate** (note 34): firm votes, forced doubt and textbook search all missed their bars in free tests. Forced doubt repairs 5% of wrong agreed panels and breaks 6% of right ones.
- **Paid tests** (notes 34-36): showing firmness, textbook look-up and the second-thoughts rule all fail to beat debate clearly. Mixing two model families does not help. When all 8 agents of both families agree on our benchmark, they are right only 54% of the time.
- **Stronger referee** (note 37): DeepSeek V4.1 Flash picks the right proposed answer 74% of the time when it is there, the vote 48%. Not confirmed better than debate or than DeepSeek alone. On 10 of 12 questions where all 8 agents agree against the answer key, DeepSeek agrees with them too.
- **A bigger model finds more** (note 38): on 684 new split questions, DeepSeek as referee beats debate by 8 points [5, 12]. DeepSeek alone beats it by as much, so the gain comes from the stronger model and not from the panel.
- **Same model, longer thinking** (note 39): a 40-question trial shows no sign that Qwen4 as referee or alone beats debate when it thinks longer. Too small to decide.
- **Spread of answers** (notes 40, 41): easy questions give one right bar, hard ones a few tempting options or one wrong bar. The shape does not tell right from wrong. On MedXpertQA the right option is less close in meaning to the question than wrong ones; on MedQA it is closer. Rules tuned on MedXpertQA can learn this quirk.
