# Experiment log

One file per experiment: question, setup, results, limits, and what it means for the math model (`../debate_math.md`) or the next experiment. Plans are written before results.

| # | Experiment | Status | Finding |
|---|---|---|---|
| [01](01_blind_recognition_test.md) | Can Qwen4 recognise the right answer in a blind pair? | done 2026-12-30 | A little: 61% over all pairs, 50% when it was losing the vote |
| [02](02_math_model_check.md) | Do the supply formulas hold on Qwen4? | done 2026-12-30 | Yes for averages; no better than a simple count on single questions |
| [03](03_split155_five_experiments.md) | Debate, blind judge, solo revision, labels-only debate, five other models | done 2026-12-30 | Debate +2.7 points over the vote. Hiding arguments changes nothing. One blind comparison scores the same as debate for about a tenth of the cost |
| [04](04_better_debate_model.md) | Can we improve the debate model? | done 2026-12-30 | Agents differ in firmness; a private re-check measures it. Tau is still unexplained |
| [05](05_confirm_lone_dissenter.md) | Fresh test: blind comparison for the lone dissenter | done 2026-12-30 | Not confirmed (+1.5 points [-4.6, +7.7]). Firmness as a trust signal repeats |
| [06](06_better_checks_firm_lone.md) | Better checks when the lone agent holds firm | done 2026-12-30 | Neither passes: rule-out -3.1 points, with arguments +2.2, both unclear |
| [07](07_other_model_checker.md) | A different model as the checker | done 2026-12-30 | No: Nemotron 3 Ultra -3.3 points [-11.4, +4.5]. These cases look limited by knowledge or answer keys |
| [08](08_hidden_confidence_model.md) | Can one hidden confidence explain debate? | step 1 done 2026-12-30 | No: tau stays about 0.4-0.5 and weighted votes lose to debate. A 4-term model predicts plain debate better than V6 |
| [09](09_formula_search_pysr.md) | Formula search with PySR | done 2026-12-30 | score = 1.39 x number of firm backers; one constant beats our six-constant formula on fresh splits |
| [10](10_full_debate_simulation.md) | Does the firmness formula explain a whole debate? | done 2026-12-31 | Predicts flips far better than head counts; gives a debate gain without tau, close to the real one on fresh splits but too small on old ones |
| [11](11_validate_formula.md) | Validate the 1.39 formula on new questions | done 2026-12-31 | Lowest error of the three compared, but narrowly missed its pass rule. Weighted re-check vote did not hold up |
| [12](12_formula_search_extended.md) | Extended PySR search | done 2026-12-31 | Nothing better than 1.39 x firm supporters; inputs, not operators, are the limit |
| [13](13_new_formula_structures.md) | New structures | exploratory 2026-12-31 | support + second thoughts + surprise: uncorrelated inputs, best error, accuracy equal to debate |
| [14](14_cheap_rule_test.md) | Cheap rule: one round plus surprise, new questions | done 2026-12-31 | **Passed.** 39.3% against 38.5% for debate, at 57% of its cost after round 0 |
| [15](15_challenge_test.md) | Challenge test | done 2026-12-31 | Agents switch more to right answers (+11.6 points [+3.0, +20.4]), but votes built on it do not beat debate |
| [16](16_other_model_check.md) | Cheap rule on saved Qwen3.8 debates | done 2026-12-31 | Not confirmed. Surprise adds nothing over a one-round vote, but one round is about as good as five: +0.2 points [-2.1, +2.6] |
| [17](17_mlp_trust.md) | Can a small network find the right answer in the reasoning text? | done 2026-12-31 | **Failed.** No gain over votes (39.8% both). A planted clue of 65% strength was found, so a clue that strong is probably not there |
| [18](18_laws_of_debate.md) | One model for the whole debate | done, exploratory | A shared pull per question improves prediction and creates momentum, but almost twice too much. Votes create pressure, arguments create doubt, neither clearly improves finding the right answer. The hidden pull mostly belongs to the question, with a small part set by the protocol. Voting over ten protocols and debate gains nothing |
| [19](19_outside_ideas.md) | New questions from ten outside agents | main ideas tested 2026-12-31, exploratory | Debate is more than drift to the favourite answer. No new way to pick the right answer. Same-job code reviewers often separate good and bad code worse after debate |
| [20](20_outside_review.md) | Outside review of notes 17-19 | done 2026-12-31 | Most claims hold. Two were wrong and are corrected: the size of momentum, and the shared pull only in same-job code panels |
| [21](21_momentum_cause.md) | What causes momentum? | done 2026-12-31 | **The agent's own written reason carries it.** Share to the rising answer: 65% with votes and own reason, 48% with votes only (+17 points [6, 28]). Peers' reasons add nothing visible |
| [22](22_fading_pull.md) | How does the hidden pull act? | done 2026-12-31 | **Part of the pull is new each round** (first estimate: half; corrected to about 30% in 23). The model now makes the right amount of momentum (Qwen4 0.50, real 0.48; Qwen3.8 0.33, real 0.41) and predicts slightly better |
| [23](23_parts_of_the_pull.md) | What does the pull belong to, and does the formula transfer? | done 2026-12-31 | **Question (strong) and round (weaker), not debate or agent.** Peers' reasons double it. Formula from 4 agents predicts 5-agent debates on new questions unchanged, momentum 0.47 (real 0.52) |
| [24](24_transfer_19_setups.md) | One formula for 21 debate set-ups? | done 2026-12-31 | **Beats votes alone in 21 of 21 without refitting.** Popularity helps in 20. Predicts too much momentum and cannot rank set-ups by accuracy |
| [25](25_who_shares_the_pull.md) | Who shares the hidden pull? | done 2026-12-31 | **Prompts share 85-100% of it, which explains why protocols end up equal.** Mixing the two Qwens does not help: same wrong answer 71% of the time |
| [26](26_what_is_missing.md) | Is anything missing from the formula? | done 2026-12-31 | **Almost nothing.** 17 extra terms on 4,442 debates: best gain 0.3% of the error on unseen questions |
| [27](27_wall_measured.md) | Can everything one model says beat one debate? | done 2026-12-31 | **No.** 42 debates, 20 protocol runs and 32 answers per question: 41.0% right, one debate 41.9%. When an answer wins over 90% of debates it is right only half the time |
| [28](28_uneven_pull_and_slips.md) | Why does the formula miss late changes? | done 2026-12-31 | Partly because of rare slips: agents leave a unanimous vote 0.16% of the time, in both models. An uneven or fading pull does not help |
| [29](29_other_family.md) | Do other model families make different mistakes? | first look, paused | First look (1 Gemma answer per question): only slightly different, adding it to the vote changes nothing |
| [30](30_is_the_wall_the_benchmark.md) | Is the wall about debate or this benchmark? | done 2026-12-31, $0.13 | **Both.** Agreeing answers are right 93% of the time on ordinary questions, 44% on ours. Debate gains 19 points on ordinary splits (later 7 on new questions, see 32), 12 on ours (Gemma). Voting gains nothing |
| [31](31_formula_on_gemma.md) | Does the Qwen formula fit another company's model? | done 2026-12-31 | **Yes for how votes move, no for how often debate ends right.** Beats votes alone on both question sets without refitting |
| [32](32_debate_gain_ordinary_questions.md) | Debate gain on 973 more ordinary questions | done 2026-12-31, $0.344 | 7 points on splits [0, 14], not 19; about 1 point over all questions |
| [33](33_one_variable_vs_current.md) | 1.39 x firm supporters against the current formula | done 2026-12-31 | Current one is better by about 6%, thanks to the pull. Adding firmness to it helps further |
| [34](34_three_ways_past_debate.md) | Three ways past debate: show firmness, forced doubt, look it up | done 2026-12-31, $0.22 | None works. Textbook passages repair some shared mistakes on ordinary questions, but the net effect is zero |
| [35](35_second_thoughts_rule.md) | Trust a lone agent when someone in the majority joins it alone? | done 2026-12-31, $0.10 | Strong signal, but debate mostly finds these answers itself. Not confirmed |
| [36](36_two_families_same_questions.md) | Gemma and Qwen4 panels on the same questions | done 2026-12-31, free | Mixing votes does not help. All 8 agree and are right only 54% of the time |
| [37](37_strong_referee.md) | DeepSeek as referee over the two panels | done 2027-01-01, $0.10 | Clearly beats the vote (+11 points); not confirmed against debate or DeepSeek alone. It repeats 10 of 12 shared "mistakes" |
| [38](38_referee_on_684_splits.md) | The same referee on 684 new split questions | done 2027-01-01, $0.93 | **First clear win over debate: +8 points [5, 12].** But DeepSeek alone does as well, so the gain is the bigger model's own ability, not a better protocol |
| [39](39_same_model_thinks_longer.md) | Qwen4 itself as referee, thinking longer | trial done 2027-01-01, $0.06 | No sign of a gain on 40 questions; too few to decide |
| [40](40_answer_distributions.md) | Do easy and hard questions have different answer distributions? | done 2027-01-01, $0.14 | Yes: easy = one right bar; hard = spread, or one tall wrong bar. But the shape hardly tells right from wrong on our benchmark |
| [41](41_tempting_wrong_options.md) | What do tempting wrong options have in common? | done 2027-01-01, free | Only weak links. The one that looked useful is a quirk of MedXpertQA: it reverses on ordinary questions |

Raw replies are in `experiments/`. That folder is ignored by git on working branches; it is on the branch `experiments/qwen4-debate-20261231`.

Paid experiments waiting for a decision: [PAID_IDEAS.md](PAID_IDEAS.md)

Overview, notes 17-41: [SUMMARY_math_model.md](SUMMARY_math_model.md)
