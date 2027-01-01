You are helping with research on a mathematical model of multi-agent LLM debate. Answer from your own thinking only. Do not use tools, do not read files, do not run commands.

SETUP. Four copies of one LLM answer a hard medical question with 10 options (A-J). If their first answers differ we call it a "split". They then debate for up to 5 rounds, seeing each other's answers and reasoning. Final answer = majority. Two models: Q4 (694 splits) and Q3 (454 splits).

WHAT WE KNOW (95% intervals in brackets)
- First answers follow a Pitman-Yor urn: answers already given tend to come again.
- Next answer of an agent ~ softmax(k*own + J*peers naming it + pull). Own answer is worth about one peer vote. J is about 1.1-1.4 in round 1.
- A hidden pull per question, shared by all agents and rounds of ONE debate, reproduces momentum (a growing answer keeps growing) without being told about it.
- Same Q4 agents re-checking alone vs in debate: weight of own answer 2.45 -> 1.53, of each peer 0.41 -> 1.34, of the right answer 0.60 -> 0.64 (no detectable change). So part of apparent conformity exists even when peers are invisible.
- Visible votes create the pressure. Arguments only loosen the grip on the own answer (-0.83 [-1.20, -0.49]); they do not detectably pull to the right answer.
- Accuracy on splits: Q4 first vote 33.5%, after 1 round 37.8%, after 5 rounds 39.0%. Q3 27.9 / 32.4 / 32.8. The right answer is among the first answers in about 65% (Q4).
- Ten very different protocols (courtroom, blind lab, tournament, audit, ranked ballots...) from the same first votes on Q3: any two give the same final answer only 60% [56, 64] of the time, yet all have about the same accuracy, and voting over all of them plus debate gives 28.6% against 30.3% for debate alone.
- The only driver above zero in all eleven protocols is popularity: how often fresh samples of the model give that answer.
- When all four first answers agree, they are right only 50% of the time.

WHAT FAILED
- One hidden pull shared by all protocols (predicted 87% agreement, measured 60%).
- A small network reading embeddings of the reasoning: no gain over votes. It does find a planted clue that is right 65% of the time.
- Weighting agents by how firmly they hold their answer; letting other models add a vote (small test); formula search for picking the right answer.

THE WALL. We can describe how agents move. We cannot tell which answer is right better than votes do.

DATA WE ALREADY HAVE (no new model calls allowed)
- Q4: full reasoning text and answer of every agent in the first round and in debate rounds, private re-checks of the same agents, a debate where only votes were visible, blind pairwise comparisons by new agents, token counts.
- Q3: votes per round for debate, for ten protocols and for about 20 changed first-round prompts, on the same 200 questions x 2 runs; 20-40 independent single answers for each of those questions.
- Question text, all 10 options, right answer, medical task, question type and body system.
- Code review panels: 4-5 reviewers scoring programs 1-5 for 5-10 rounds, with same or different jobs, and with a planted always-reject reviewer; a static analyser gives labels.
- Local small tools only: regression, simulation, embeddings with a 0.6B model, symbolic regression.

YOUR LENS: @@LENS@@

TASK. Propose exactly 3 questions we have probably NOT thought of, seen through your lens. At least one should question an assumption above. No generic advice such as "use a bigger model" or "collect more data". For each use exactly this form:
### <short title>
- Question:
- Why it could matter:
- Test with the data above (exact comparison, formula or statistic):
- Prediction if the idea is true, with a rough number:
- Result that would kill it:
- Most likely boring explanation, and how to rule it out:
Finish with one line: "Best bet: <title> because <reason>". Plain words, under 700 words in total.
