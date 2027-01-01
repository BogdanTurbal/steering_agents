# Handover: what limits debate, and a stronger referee

For Bohdan and the agent working with Bohdan. Written 2027-01-01. Branch: `experiments/qwen4-debate-20261231` (based on `feat/communication-protocols`, not merged, no pull request). It continues `docs/handover_qwen4_debate_experiments.md`, which covers experiments 01-16. This one covers 17-38.

**Read first:** `report/debate_limits_followup/debate_limits_followup.pdf` (7 pages, all findings in plain language).

## In short
1. **A stronger model beats debate.** On 684 questions where four Qwen4 agents disagreed, DeepSeek V4.1 Flash choosing between their answers beats the saved debate by 8.4 points [4.7, 12.4].
2. **The panel adds nothing overall.** DeepSeek alone scores the same (-0.2 points [-3.8, 3.5]).
3. **Your choice model was missing one part:** a hidden pull that all agents share. With it, predictions improve, and the formula carries over to other set-ups and models without refitting.
4. **That pull explains why your ten protocols scored about the same.** Most of it belongs to the question, and changing the prompts hardly changes it.
5. **More output from one small model does not help.** 42 debates plus 20 protocol runs plus 32 answers per question: no better than one debate.
6. **MedXpertQA makes agreement look bad.** When all 4 Gemma agents agree, they are right 95% of the time on MedQA and 44% on MedXpertQA.

Brackets are 95% intervals. "Split" means the first answers disagree.

## What was done, in order
| Notes | Work | Outcome |
|---|---|---|
| 17 | Small neural network on the reasoning texts | No gain over votes |
| 18-20 | One model for the whole debate, outside ideas, outside review | Shared pull found. The review caught two wrong claims, both corrected |
| 21 | 468 paid calls: what makes a growing answer keep growing? | The agent's own written reason |
| 22-28 | What the pull is, transfer tests, missing terms, the limit of one model | The formula below; nothing simple is missing |
| 29-32 | Gemma, and ordinary questions (MedQA) | Debate gains about 10 points on splits there [4, 16], about 1 over all questions |
| 33 | Your choice model, the 1.39 formula and the current one on the same answers | The current one has the lowest error of the three |
| 34-36 | Show firmness, forced doubt, textbook look-up, trust a lone agent, mix two families | None beats debate clearly |
| 37-38 | DeepSeek as referee and alone | Points 1 and 2 above |

Paid runs in this part: $2.09.

## The formula now
Next answer, among the answers somebody holds now:

    score = k * (my answer) + c * (number of peers who hold it) + push * (right answer) + pull
    P(answer) is proportional to exp(score)

- Round 1 has its own `k` and `c`.
- `pull` is random and shared by all agents: a part per question (size 1.25 on Qwen3.8) and a part redrawn each round (0.79).
- Code: `experiments/pull23_20261231/pm.py`.
- **It describes debates. It cannot choose an answer**, and it cannot rank protocols by accuracy.

Against your model on 155 questions, with knowledge from 4 fresh answers: error 0.444 against 0.497 with your numbers and 0.490 refitted. You used 40 samples per question, so your model may do better than this. With private re-checks as knowledge (528 questions) the gap to the refitted version is not certain: 0.011 [-0.003, 0.027].

## What we would like from you
All of it is free.

1. **Recompute the main result** from `experiments/beyond34_20261231/paid_ref2.jsonl` with your own code. Check how ties and missing answers are counted: 61 of 1,368 answers are missing. The worst case gives +7.5 points [3.9, 11.3].
2. **Refit your choice model with 40 samples per question plus the shared pull.** Does the pull still help?
3. **Is the pull the same thing you see across your ten protocols?** Plain debate and six other first-round set-ups share 85-100% of it.
4. **Find a clinician** for ten questions where Gemma, Qwen4 and DeepSeek agree against the key: Text-1135, 1456, 2006, 2117, 2170, 2381, 242, 305, 559, 765.
5. **Tell us if you would build on this:** is a cheap panel with a strong referee still interesting when the referee alone does as well?

Please reply with: what you recomputed, what matched, what did not, and which claim you trust least.

## Next experiment we suggest (not run, needs approval)
Let the referee also pick an option nobody proposed. When somebody has the right answer, the short list helps DeepSeek (71% against 64% alone). When nobody has it, the list costs everything (0% against 15%). Same 684 questions, about $0.50.

## Where things are
| What | Where |
|---|---|
| Plans, results and limits, one file per experiment | `notes/experiments/`, start with `README.md` there |
| Overview of the math | `notes/experiments/SUMMARY_math_model.md` |
| Guide to folders and raw data | `experiments/README.md` |
| DeepSeek answers | `experiments/beyond34_20261231/paid_ref2.jsonl` (684 questions), `paid_referee.jsonl` and `paid_referee_pilot.jsonl` (first 94) |
| Gemma answers and debates | `experiments/family26_20261231/gemma_*.jsonl` |
| All debates in one compact file | `experiments/laws18_20261231/all.json` |

## Run the main checks
No API calls, no key needed. From the repository root:

    (cd experiments/beyond34_20261231 && uv run --with numpy python3 ref2_an.py)     # DeepSeek on 684 questions
    (cd experiments/beyond34_20261231 && uv run --with numpy python3 ref_an.py)      # DeepSeek on the first 94
    (cd experiments/beyond34_20261231 && uv run --with numpy python3 analyze34.py)   # look-up and firmness
    (cd experiments/momentum21_20261231 && uv run --with numpy python3 analyze.py)   # growing answers
    (cd experiments/family26_20261231 && uv run --with torch --with numpy --with scipy python3 v6cmp.py)  # formulas compared

Some scripts read your Qwen3.8 runs. Put them next to the repository first:

    git worktree add ../followup origin/healthcare-followup-20261230
    (cd experiments/beyond34_20261231 && uv run --with numpy python3 doubt.py)       # forced doubt

Set `BF=/other/path` if they are somewhere else.

## Traps
- **These scripts cost money:** `referee.py`, `referee2.py`, `paid34.py`, `remote.py` and everything in `scripts/openrouter/`.
- **Accuracy on splits looks low** because splits are the hard questions. Do not compare it with accuracy over all questions.
- **"Stronger model" mixes two things:** another model and much longer reasoning. DeepSeek may also have seen MedXpertQA in training. We did not check this.
- **The look-up test is a different set-up** (agents with a tool). Do not list it as a better debate.
- **In note 18, trust the corrections.** Its momentum match and its limit estimate were revised in notes 20-23.
- **Not in the branch:** the textbook passages (copyright) and the text vectors of experiment 17. `experiments/README.md` says how to rebuild them.

## Please do not
- Start new paid runs without asking Bohdan and Demian first.
- Use the 684 questions to tune a referee and then report the result on them as a new test.
