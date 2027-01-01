# 18. One model for the whole debate

**Date:** 2026-12-31. **Status:** done. **Cost:** none (saved data, Mac only). **Folder:** `experiments/laws18_20261231/`. Exploratory: questions were seen before; formulas are still scored on held-out questions.

## Goal
Explain the whole system with a few causes, so that known effects (conformity, inertia, momentum, shared mistakes) appear by themselves.

## The model so far
1. **First answers: an urn with discount.** Chance of an answer already given n_o times among n: (n_o - d)/(n + s). Chance of a new one: (s + d*kinds)/(n + s). s = 0.14, d = 0.16. Error 0.6739, flexible model 0.6750 (`base.py`).
2. **Moves: own answer counts about as one more vote.** Chance ~ exp(J * votes for it, own included). J in round 1: Qwen4 1.36 [1.27, 1.52], Qwen3.8 1.08 [0.96, 1.22]. As accurate on held-out questions as a 5-number table, with 4 and 5 agents (`potts.py`). On Qwen4 the own vote is worth slightly more (+0.19 [0.08, 0.30]).
3. **A hidden pull per question**, the same for all agents and rounds: normal noise (sigma) plus an average push to the right answer (tau). Held-out gain: Qwen4 0.032 [0.010, 0.056], Qwen3.8 0.045 [0.007, 0.092] (`shared.py`). tau = 0.83 in both models, sigma 1.19 and 1.46.

The urn theory of debate ("debate adds nothing on average", arXiv 2508.17536) fits moves clearly worse than the exponential rule: 0.042 [0.023, 0.060] worse than the 8-number table.

## What it explains without being told
| Effect | Qwen4: real / model / model without shared pull | Qwen3.8 |
|---|---|---|
| Momentum (a growing answer keeps growing) | +0.48 / **+0.91** / +0.12 | +0.41 / **+0.70** / +0.05 |
| Pull away from first-round votes | -0.51 / **-0.92** / -0.15 | -0.30 / **-0.80** / -0.07 |
| Agents changing in rounds 1-5, first and last | 34%, 1% / 35%, 1% / 35%, 2% | 44%, 3% / 44%, 2% / 42%, 6% |
| Pull back to own first answer | -0.07 / **-0.35** / -0.02 | -0.08 / **-0.31** / 0.00 |

- **Corrected after review (note 20).** The first version showed an almost exact momentum match (+0.52 and +0.42). That came from a bug: simulated agents could return to answers nobody held any more. Fixed (`emerge_fixed.py`), the model gives momentum in the right direction but almost twice too strong. A shared pull is enough to create momentum; the model does not reproduce its size. Note 21 tested the cause directly: with all reasons hidden, momentum was not seen. With only the agent's own reason visible it came back. So the pull does not act on its own, as modelled here; if it causes momentum, it works through what the agent wrote. **Update:** the size problem is mostly solved in note 22, by letting part of the pull be new each round.
- Group inertia comes from agreement. Single agents do not harden with time (`effects.py`).
- **Miss:** the model expects agents to leave their first answer behind more than they do.

## Predictions of other experiments, fitted on debates only (`predict.py`)
| | Predicted | Measured |
|---|---|---|
| Blind comparison right, 155 splits / 800-question set | 0.635 | 0.642 [0.578, 0.704] / 0.568 [0.503, 0.628] |
| Right agent switches to a wrong rival | 0.128 | 0.114 [0.075, 0.158] |
| Agent switches to a right rival | 0.324 | 0.236 [0.179, 0.292] |

Two hits, two too optimistic.

## Overreaction (`herd.py`)
On splits where someone is right, one vote is worth 0.14 [0.03, 0.27] (Qwen4) or 0.26 [0.10, 0.44] (Qwen3.8) in log-odds. Agents react with 1.33 and 1.08 per peer: 9 [5, 48] and 4 [2, 10] times more. But with a shared pull, lowering the reaction barely changes simulated accuracy, so overreaction is not the main cost.

## Limit
If the shared pull were read perfectly, 43% of Qwen4 splits would be right; debate reaches 39%. Assumes the pull is unrelated to the first votes, so this is a rough number.

## Related papers
- arXiv 2608.16578 and 2605.10721: physics-style models of agent groups, two opinions, bias per question. So the exponential rule is not new. New here, as far as we found: the pull is estimated jointly with the right answer, explains momentum, and gives a limit.
- arXiv 2606.02646: effective team size; dense debate gives about one independent voter.
- arXiv 2606.29270: a trained classifier that overturns majorities from debate logs (mixed models). Similar aim to our surprise rule.
- arXiv 2610.09824: conformity, polarization, inertia.

**Later rounds and the urn (note 20).** "Own answer = one vote" is a round-1 result. Later the pressure is lower, and on Qwen3.8 the own answer is worth less than a peer (-0.25 [-0.42, -0.04]). The discount urn is not clearly better than the plain one (+0.003 [-0.002, +0.008]).

**Popularity against hidden pull (note 20).** `field.py` counted the debate's own first votes as popularity. With clean samples the hidden pull adds more on top of popularity, not less: Qwen4 +0.037 [0.022, 0.054], Qwen3.8 +0.074 [0.049, 0.102] (reviewer's numbers). The theta, sigma and tau values from `field.py`, used in the protocol predictions below, are contaminated.

## Real peer pressure against shared opinion (`causal.py`)
Same 2,060 Qwen4 agents, same first answers, 528 questions. Once they re-check alone (peers invisible), once they see their peers.

| Weight on | Alone | In debate | Difference |
|---|---|---|---|
| Own answer | 2.45 [2.29, 2.68] | 1.53 [1.41, 1.69] | **-0.92 [-1.18, -0.72]** |
| Each peer | 0.41 [0.32, 0.52] | 1.34 [1.21, 1.49] | **+0.92 [0.80, 1.06]** |
| Right answer | 0.60 [0.37, 0.83] | 0.64 [0.43, 0.85] | **+0.04 [-0.16, 0.27]** |

- **Debate does not make an agent better at seeing the right answer.** That weight is the same alone and in debate, within about 0.2.
- **31% [25, 37] of apparent conformity is not pressure.** Peers who cannot be seen already predict the agent, because all share the same pull. Studies without this control overstate conformity.
- Own weight falls by as much as each peer weight rises. This may be a coincidence; it needs a second model.
- An agent with no support keeps its answer 74% of the time alone, 13% in debate.
- Correction to the overreaction section: 1.33 per peer includes shared opinion. Real pressure is 0.92, still about 7 times the 0.14 a vote is worth.

## Best reading of the votes, derived from the model (`decode.py`, 5-fold)
- Qwen4: after one round 39.0%, equal to full debate (+0.1 points [-1.7, +1.8]); plain vote after one round 37.8%. Qwen3.8: 31.7% against 32.8%.
- After five rounds the derived rule equals the plain vote. If the model is right, votes hold almost nothing more about the right answer.
- A private pull for each agent adds nothing (fitted size 0.02-0.04).

## Formula searches, test on unseen questions (`score.py`)
| Part | Formula found | Against the best theory |
|---|---|---|
| First answers | log(max(0.4, n)): the plain urn | -0.004 [-0.009, +0.001], theory kept |
| Trust in an answer from repeated samples | n / (n - exp(n)) | +0.007 [0.002, 0.012], small gain |
| Moves, all rounds | -rival + min(rounds held, tanh(growth)), no fitted numbers | +0.001 [-0.008, +0.012], as good as 8 numbers |
| Which answer is right | nothing useful | -0.076 [-0.147, -0.016], worse than votes + surprise |
| Firmness alone | sigmoid(0.8 + peers who agree) | +0.001 [-0.009, +0.010], as good |
| Is an agent right | nothing useful | -0.003 [-0.010, +0.005] |

Searches were short (2 x 200 s on slow cores).

## Votes pull, arguments create doubt (`causal2.py`, `args.py`)
Change from re-checking alone to debate round 1, per question set:

| Set | Own answer | Each peer | Right answer |
|---|---|---|---|
| Set 1 (155 questions) | -0.92 [-1.31, -0.62] | +0.87 [0.67, 1.10] | +0.01 [-0.31, +0.41] |
| Set 2 (three against one) | -1.02 [-1.52, -0.48] | +0.84 [0.71, 1.20] | -0.21 [-0.75, +0.63] |
| Set 3 | -0.71 [-1.07, -0.30] | +1.18 [0.90, 1.49] | +0.21 [-0.33, +0.62] |
| Set 1, arguments hidden | -0.11 [-0.50, +0.35] | +0.91 [0.66, 1.18] | +0.09 [-0.28, +0.45] |

Direct test, same 616 agents, effect of adding arguments to visible votes: own answer **-0.83 [-1.20, -0.49]**, each peer -0.06 [-0.26, +0.17], right answer -0.05 [-0.38, +0.33].

- Votes give the pressure. Arguments only make an agent less attached to its own answer. Neither makes it better at finding the right one.
- So the equal -0.92 / +0.92 was a coincidence of two separate forces, not a law: with arguments hidden the two do not cancel (+0.84 [0.15, 1.48]).
- Idea to check: every protocol is a different way of sampling the same hidden pull. That would explain why ten protocols score about the same. **Checked below on ten protocols: false in this strong form.**

## One pull, many protocols (`protocols.py`, `unified.py`)
The pull is kept fixed. Only pressure from peers and attachment to the own answer change. 155 Qwen4 splits.

| Protocol | Predicted | Measured |
|---|---|---|
| Debate, 1 / 5 rounds | 0.386 / 0.423 | 0.410 [0.335, 0.484] / 0.426 [0.348, 0.506] |
| Votes only, 1 / 5 rounds | 0.382 / 0.413 | 0.394 [0.324, 0.465] / 0.426 [0.348, 0.503] |
| Alone, 1 / 5 rounds | 0.380 / 0.421 | 0.377 [0.308, 0.448] / 0.385 [0.316, 0.455] |
| New agent compares the top two, 8 votes | 0.430 | 0.419 [0.345, 0.494] |

All seven fall inside the measured range, but this is a **weak test**: the ranges are about 15 points wide, and a constant 0.41 would also fit. The debate rows were part of the fit, and the attachment change (+0.83) was measured on these same questions. Largest miss: re-checking alone for 5 rounds (+3.6 points too high).

**Limit, if the pull were read perfectly:** 42.5% on all 714 Qwen4 splits, 45.2% on these 155. Debate reaches 39.0% (694 finished splits). The right answer is proposed in 65.3%. This is a model estimate, not a measurement. **It assumes one pull shared by all protocols, which the ten-protocol test below rejects, so do not rely on this number.**

## Ways around the limit
- **Other models as an extra vote** (`other.py`, 155 splits): three Nemotron models add no more than one more Qwen4 answer. Best case +1.3 points [-6.8, +9.4]; the smallest one is worse. Too few questions to exclude a useful gain.
- **Spotting questions where all four agree but are wrong** (`blindspot.py`, 1,234 questions, 50.1% right): AUC 0.553 [0.520, 0.584] from text, 0.567 [0.538, 0.599] from answer length and spread. The control with shuffled labels gave 0.532 [0.502, 0.563], so the text result is not clearly above noise.
- **Private pull per agent:** makes held-out predictions slightly worse on both models.

## Ten protocols: they agree less than the debate model predicts (`onepull.py`, `partpull.py`)
Qwen3.8, 185 splits, 113 questions. Debate and ten other protocols start from the same first votes. The model was fitted on debates only (these debates included); the outcomes of the ten protocols were not used.

| | Measured | One shared pull | No shared pull |
|---|---|---|---|
| Two protocols end on the same answer (45 pairs) | **0.597 [0.558, 0.639]** | 0.867 | 0.693 |
| Average protocol right | 0.299 | 0.344 | 0.359 |
| Vote over debate and all ten protocols right | **0.286 [0.208, 0.367]** | 0.346 | 0.372 |

- **The model fails here, but not necessarily because of the pull.** The simulation gave every protocol the vote pressure of plain debate. Most protocols hardly use the first votes (see the drivers table below), so they should agree less.
- **Corrected after experiment 19:** an earlier version said the pull belongs to a question under one protocol. That went too far. Plain debate repeated with other first votes ends the same 63.8% [56.9, 70.8]; the model says 59.6% if the pull belongs to the question and 40.3% if it is redrawn each run. With other first votes, the same protocol agrees with itself 59.7% and with another protocol 56.0%, a gap of only 3.7 points [0.8, 6.8]. So most of the pull is shared and a small part depends on the protocol.
- Protocols closest to debate (corridor consults, ranked ballot, sealed appeals) agree with it and each other 0.750 [0.701, 0.797]; the other seven agree among themselves 0.568 [0.529, 0.611]. This grouping was chosen after seeing the results.
- **Different answers, same accuracy.** No protocol differs clearly from debate (largest: blind lab +3.8 points [-2.7, +10.8]). Voting over all eleven: -1.6 points against debate [-5.5, +2.7].
- After the fact, a pull that is about 30% shared fits the agreement. With the old push to the right answer (tau 0.83) it then predicts a pooled score of about 0.38, above the measured range. With no push at all it predicts 0.26. So on this set the push to the right answer looks weaker than the debate fit said.
- At least one of the eleven was right on 0.611 [0.524, 0.696] of splits, about the same as the right answer being among the first answers (0.584). That is not reachable accuracy: someone would have to know which one to trust.

**What this changes:** the momentum result stands, since it is about one debate. The limit estimate and the explanation "all protocols read the same pull" do not. The direct evidence for a wall is now the pooled vote: eleven protocols together are no better than one.

## What sets the pull inside a protocol (`drivers.py`)
Final answer among the first answers, same 185 Qwen3.8 splits, six possible drivers fitted together. Exploratory: 66 effects, so a single interval just above 0 means little.

| Driver | Debate | Average of ten protocols | Above 0 in how many of 11 |
|---|---|---|---|
| Popularity (how often fresh samples give this answer, log) | +0.52 [0.19, 0.88] | +0.47 | **11** |
| First votes | +0.90 [0.65, 1.29] | +0.24 | 3 (debate, corridor consults, sealed appeals) |
| Right answer | +0.42 [-0.05, +1.06] | +0.25 | 1 (blind lab), positive in all 11 |
| Letter position | -0.12 | +0.05 | 1 (evidence board) |
| Named by agent 1 / agent 4 | -0.24 / -0.04 | -0.14 / -0.03 | 0 / 0 |

- The part of the pull that protocols share is mostly the model's own prior opinion. Protocols differ in how much they listen to the votes.
- This fits the pooled-vote result: all protocols lean on the same prior, so combining them adds little about the truth.

**Correction:** the popularity samples above included the debates' own first votes (80% of the first four answers matched). With clean samples (`drivers_clean.py`) the result holds: debate +0.48 [0.17, 0.84], average of ten protocols +0.45, above 0 in all 11.

## Do the laws hold for code-review scores? (`scores.py`, `scores_field.py`)
Reviewers score programs 1-5. Next score ~ softmax over the five scores, held-out programs.

**Votes against averaging.** The vote law beats "move towards the average" on 4 of 5 sets. It loses on one (neutral, same job), where reviewers follow lower scores far more than higher ones (3.31 against 0.49 per peer).

**Shared hidden pull** (gain in log-likelihood per split panel). **Corrected after review (note 20):** the first version left out effects already known from the vote test, namely that lower scores pull harder and that each job has its own strictness.

| Panel | Split panels | First version | Corrected (`scores_field_fixed.py`) |
|---|---|---|---|
| Same job, neutral | 50 | +1.64 [0.98, 2.53] | +0.16 [-0.06, +0.46] |
| Same job, taint | 28 | +0.99 [0.29, 1.71] | **+1.24 [0.48, 2.24]** |
| Same job, second code set | 87 | +1.56 [1.02, 2.17] | **+1.30 [0.85, 1.77]** |
| Different jobs, neutral | 83 | +0.12 [-0.07, +0.33] | **+0.30 [0.06, 0.56]** |
| Different jobs, taint | 32 | +0.24 [-0.12, +0.62] | not rerun by me; reviewer +0.12 [-0.16, +0.44] |

- **The claim "only same-job panels share a pull" is withdrawn.** A shared pull shows on three of five sets, one of them with different jobs. On the neutral same-job set, following the lowest score explains the effect.
- Different jobs do keep reviewers apart: own answer weighs 2.4-4.0 against 0.9-1.3 with the same job. On the neutral set each job also has its own strictness (+0.025 [0.016, 0.033] over votes); an earlier version denied this.
