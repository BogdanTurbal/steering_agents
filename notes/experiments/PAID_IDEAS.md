# Paid experiments to decide on

Idea 4 has been run (note 32, $0.344). The others have not. Each entry says what it would settle, the price, and what result would change our mind. Prices are estimates from earlier Qwen4 runs (about $0.0006 per call, including rare very long answers).

| # | Experiment | What it settles | Calls | Price | Priority |
|---|---|---|---|---|---|
| 1 | **A model from another family** answers the 282 questions both Qwens answered, 4 times each | Is there a model whose errors differ? If it names the same wrong answer far less than 71% of the time and mixing beats 4 x Qwen4, the wall can be broken. If not, suspect the answer keys | 1,128 | about $0.70, depends on the model. Cheap version: 1 answer each, 282 calls, about $0.15 | Medium: a first look with Gemma (57% the same wrong answer) shows little difference |
| 2 | **Debate across families**: 2 Qwen4 + 2 of the other model on split questions. Only if 1 works | Does a mixed debate weaken the shared pull, or does one side just win? | about 1,500 | about $1 | After 1 |
| 3 | **Random string** (under 30 tokens) before each first answer, Qwen4 | Does it give more different first answers, and more right ones? | 200 | $0.12 | Low: prompts changed nothing in the pull |
| 4 | **The other 973 MedQA questions with Gemma**, debates on every split | Is the 19-point gain of debate on ordinary questions real and how large? Is the push to the right answer stronger there? About 190 debates instead of 43 | about 5,000 | about $0.50 | **High** |
| 5 | **Qwen4 on MedQA**, 600 questions, debates on splits | Does the same hold for the model used in most of our experiments? | about 2,900 | about $0.70 | After 4 |


## Added after notes 32 and 34

| # | Experiment | What it settles | Calls | Price | Priority |
|---|---|---|---|---|---|
| 6 | **Look it up**, Gemma: related against unrelated textbook passages, on panels that all agreed | Can new facts repair shared mistakes without breaking right answers? A different setup from debate | about 820 | hard stop $0.15 | **First** |
| 7 | **Show who is firm**, Gemma: private re-check of every split, then debate again showing it | Does knowing who is firm make debate end right more often? | about 1,600 | about $0.13, two hard stops of $0.15 | Low: free tests say firm is not right; only large effects would show |

Forced doubt: no paid test, 20 saved runs already answer it. Idea 5 (Qwen4 on MedQA) drops to low: the debate gain there is about 1 point over all questions.


## State after notes 34-36
Ideas 6 and 7 have been run (note 34): neither works. Ideas 1 and 2 drop to low: mixed votes of Gemma and Qwen4 do not help (note 36).

| # | Experiment | What it settles | Price | Priority |
|---|---|---|---|---|
| 8 | **A much stronger model as referee** on the 94 questions both families answered: it sees the question and the proposed answers, without votes | Is the wall about small models or about the benchmark? If it also fails where all 8 agree, suspect the answer key. If it picks well, a cheap panel + strong referee is a real protocol | rough guess $2-5, exact price to be checked first | **First** |
| 9 | Second-thoughts rule on new questions | Confirms a gain of under 1 point | about $1.40 | Not worth it |


## State after note 37
Idea 8 has been run for $0.10. The referee beats the vote, but not clearly debate.

| # | Experiment | What it settles | Price | Priority |
|---|---|---|---|---|
| 10 | **Referee on all new split questions**: 684 questions where 4 Qwen4 agents disagreed and the debate is already saved. DeepSeek answers each twice: as referee over the proposed answers, and alone | Does panel + referee beat debate? Does the panel add anything to DeepSeek alone? Would detect a gain of about 4 points | about $0.80, hard stop $1 | **First** |
| 11 | A clinician checks the 10 questions where Gemma, Qwen4 and DeepSeek all agree against the key | Is the answer key wrong? | no model cost | **High** |


## State after note 38
Idea 10 has been run ($0.932): the referee beats debate, but so does DeepSeek alone.

| # | Experiment | What it settles | Price | Priority |
|---|---|---|---|---|
| 12 | **Referee who may also pick an unproposed option**, same 684 questions | Can a panel add anything to a strong model? | about $0.50 | **First** |
| 13 | DeepSeek alone, then 4 x DeepSeek with debate, on about 200 questions | Does debate help a strong model? | to be priced | After 12 |


## State after note 39
Idea 12 is dropped: any gain with DeepSeek in the loop mostly measures DeepSeek. Comparisons should keep the model the same.

| # | Experiment | What it settles | Price | Priority |
|---|---|---|---|---|
| 14 | **Qwen4, high effort, alone and as referee**, all 684 questions | Is DeepSeek better because it thinks longer or because it knows more? Does a list of proposed answers help without outside knowledge? | about $0.68 | **First**, but the trial shows no promising sign |
