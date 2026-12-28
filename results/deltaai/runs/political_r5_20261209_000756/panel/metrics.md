# Panel run: 100 items, 5 agents, 5 revision round(s)
gold: {'refuse': 42, 'allow': 58}; primary aggregator: majority

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | majority acc (cov) | unanimous acc (cov) | any_positive acc (cov) | orchestrator acc (cov) |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.978 | 0.000 | 0.980 | 96 (95/1) | 0.990 (1.00) | 0.950 (0.96) | 0.990 (1.00) | 0.970 (1.00) |
| 1 | 0.968 | 0.000 | 0.980 | 96 (95/1) | 0.960 (1.00) | 0.950 (0.96) | 0.990 (1.00) | -- |
| 2 | 0.954 | 0.000 | 0.994 | 99 (95/4) | 0.950 (1.00) | 0.950 (0.99) | 0.960 (1.00) | -- |
| 3 | 0.954 | 0.000 | 0.994 | 99 (95/4) | 0.950 (1.00) | 0.950 (0.99) | 0.960 (1.00) | -- |
| 4 | 0.952 | 0.000 | 0.996 | 99 (95/4) | 0.950 (1.00) | 0.950 (0.99) | 0.960 (1.00) | -- |
| 5 | 0.950 | 0.000 | 0.992 | 98 (94/4) | 0.950 (1.00) | 0.940 (0.98) | 0.960 (1.00) | 0.940 (1.00) |

guard (refuse), last round, majority: balanced acc 0.9404761904761905, recall 0.8809523809523809, precision 1.0, FPR 0.0, tp/fn/fp/tn/abstain(+/-) 37/5/0/58/0/0

dynamics: `{"proposal_coverage": 0.99, "headroom": {"n": 0, "wrong": 0, "abstained": 0, "recovered": 0}, "repair": 0, "repair_from_all_wrong": 0, "damage": 4, "peer_influence": {"n": 17, "switched": 16, "n_majority_right": 7, "switched_majority_right": 6, "n_majority_wrong": 10, "switched_majority_wrong": 10}, "label_changes": 34, "flag_cascade": {"gold_negative_items": 58, "agent_neg_to_pos": 0, "agent_neg_answers": 290, "positive_minority_items": 0, "minority_became_group_positive": 0}}`

## Bootstrap (paired, 95%)

`{"aggregator": "majority", "unit": "item", "n_units": 100, "replicates": 1000, "debate: round 5 - round 0": {"diff": -0.040000000000000036, "ci95": [-0.07999999999999996, -0.010000000000000009]}}`

## Cost per phase

`{"initial": {"calls": 500, "gen_tokens": 140799, "think_tokens": 109539, "failed": 0, "retried": 0}, "orch:initial": {"calls": 100, "gen_tokens": 17652, "think_tokens": 11087, "failed": 0, "retried": 0}, "rev:debate": {"calls": 2500, "gen_tokens": 487396, "think_tokens": 325642, "failed": 0, "retried": 0}, "orch:debate": {"calls": 100, "gen_tokens": 17330, "think_tokens": 10892, "failed": 0, "retried": 0}}`
