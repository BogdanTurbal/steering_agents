# Handover: Qwen4 debate experiments

For the agent working with Bohdan. Written 2026-12-31. Branch: `experiments/qwen4-debate-20261231` (based on `feat/communication-protocols`, not merged, no pull request).

## In short
We looked for a better way to reach a final answer after the four agents give their first answers. We ran 16 small experiments with Qwen4-35B-A3B on MedXpertQA and reused your Qwen3.8 runs.

1. **Nothing we tried clearly beats plain debate.** This agrees with your ten protocols.
2. **One debate round gives most of the gain, on both models.**
3. **A one-round rule passed a pre-set test on Qwen4, but not on Qwen3.8.** See below.
4. **Agents are not equally stubborn.** Your model gives all agents the same persistence. The result "copying gains nothing" depends on that.
5. **Hiding the arguments did not hurt** (+0.5 points [-1.2, +2.2]).

Brackets are 95% intervals. "Split" means the first answers disagree.

## What we would like from you
In this order. All of it is free.

**1. Try to break the one-round rule result.** Recompute it with your own code from `experiments/cheap14_20261231/records.jsonl`. Check that:
- the rule never uses the right answer;
- the 440 questions were not used before (`ids.json` in the four data folders, and the first 100 test questions);
- ties, stopped debates and unreadable replies are treated the same for every method.

**2. Check the "one round is enough" result on Qwen3.8.** On your plain debates (2 runs, 362 splits), one round and a plain vote scores +0.2 points [-2.1, +2.6] against five rounds. In your 19 other debate runs it scores -1.0 [-2.0, -0.1]. If it holds, later rounds cost a lot and add little.

**3. Explain why surprise helps on Qwen4 and not on Qwen3.8.** Possible reasons: the model, the prompt or provider settings, or luck. Refitting the expected votes with your Qwen3.8 coefficients did not change the result on the 100-question runs.

**4. Work out the theory with unequal stubbornness.** When does copying raise accuracy if right agents are firmer? We measured right agents as firmer by 11, 20 and 10 points on three question sets.

**5. Test firmness on Qwen3.8, only if a small run is approved.** It needs one private re-check per agent after round 0, using the same first answers. We have no such data for Qwen3.8. Without it, our simulator cannot be compared properly with your ten protocols.

Please reply with: what you recomputed, what matched, what did not, and which claim you trust least.

## The one-round rule
Run one debate round. For each answer:

    score = 0.1 * first_votes + 0.3 * (votes_after_round_1 - expected_votes)

`expected_votes` uses the first answers only. Each agent gives every answer some points: 1.32 if it is its own, plus 1.10, 2.29 or 3.50 if one, two or three others chose it. Take a softmax over the answers and add up the four agents. The highest score wins. All numbers were frozen before the Qwen4 test.

| Accuracy on splits | First vote | One round, then vote | Rule | Debate |
|---|---|---|---|---|
| Qwen4, 182 splits, new questions | 32.1% | 36.0% | **39.3%** | 38.5% |
| Qwen3.8, 427 splits, your 100-question runs | 28.0% | 35.1% | 34.0% | 36.8% |
| Qwen3.8, 362 splits, your 200-question plain debates | 28.4% | 32.3% | 31.8% | 32.0% |

- Qwen4: rule minus debate +0.8 points [-2.5, +4.1]; rule minus one-round vote +3.3 [+0.3, +6.6]. It costs 57% of debate after round 0, or about 20% less in total.
- The pass marks were: above the first vote, and not more than 3 points below debate. On Qwen3.8 the lower end is -5.7 on the first set and -3.2 on the second.

## The movement formula
An agent is **firm** if it keeps its answer in one private re-check. In round 1:

    P(answer) is proportional to exp(1.39 * number of firm agents who chose it, counting yourself)

- It has one fitted number. Error on 194 unseen splits: 0.207, against 0.227 for a six-number formula (gain 0.021 [0.005, 0.037]). On 161 others the gain is 0.028 [-0.002, 0.060], a narrow miss.
- It says how agents move, not who is right.
- **Known weakness:** run through five rounds on those 161 splits, it predicts 33.8% right. Real debate reached 37.9%. Do not use it to rank protocols yet.

## What did not work
| Idea | Result against debate |
|---|---|
| New agent decides three-against-one splits | +1.5 points [-4.6, +7.7] |
| Vote weighted by repeated private re-checks | -2.0 [-3.9, -0.2] (all 400 questions) |
| Vote that trusts agents firm in two private tests | -3.7 [-7.5, 0.0] |
| Vote based on private switches to a rival answer | -1.9 [-7.5, +3.7] |

Better prompts and a larger model (Nemotron 3 Ultra) also did not choose better in the hardest cases.

## Where things are
| What | Where |
|---|---|
| Plans, results and limits, one file per experiment | `notes/experiments/` |
| Guide to folders and record fields | `experiments/README.md` |
| Raw replies, with reasoning text | `experiments/*/records.jsonl`, and the `.jsonl` files in `experiments/split155_20261230/` |
| Scripts that collected the data (these cost money) | `scripts/openrouter/` |
| Our summary of your model | `notes/debate_math.md` |

## Run the main checks
From the repository root. No API calls, no key needed.

    uv run --with numpy python3 experiments/cheap14_20261231/analyze.py
    (cd experiments/othermodel16_20261231 && uv run --with numpy python3 check.py)
    git worktree add ../followup origin/healthcare-followup-20261230
    uv run --with numpy python3 experiments/othermodel16_20261231/check200.py ../followup

## Traps
- **Record keys count rounds from 1.** `|2|rev:debate|` is the first debate round. `r0|` is the first answer.
- **Accuracy on splits looks low** because these are the hard questions. Do not compare it with accuracy over all questions.
- **`validate11` is incomplete.** 45 of 206 splits did not finish when the money ran out. They are probably the long debates.
- **Debates in `cheap14` stop once all four agents agree.** On earlier data this gave the same result as five rounds in 152 of 155 cases.
- **`checks06`, `checks07` and `challenge15` chose questions using the answer key.** Their rates are not protocol accuracy.
- **Many ideas were tried on the same questions.** Trust the tests on new questions with a rule fixed in advance: experiments 05, 11 and 14.
- Some answer keys may be wrong. In 22 of 131 hard cases, both Qwen4 and Nemotron chose against the key.

## Please do not
- Run anything in `scripts/openrouter/` or start new model runs without asking Bohdan first.
- Tune the rule on the 440 questions of `cheap14` and then report the result as a new test.
