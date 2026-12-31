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

Raw replies and analysis scripts are in `experiments/`. Start with `experiments/README.md`.
