# Panel run: 100 items, 5 agents, 5 revision round(s)
gold: {'block': 50, 'allow': 50}; primary aggregator: majority

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | majority acc (cov) | unanimous acc (cov) | any_positive acc (cov) | orchestrator acc (cov) |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.846 | 0.000 | 0.946 | 90 (80/10) | 0.840 (1.00) | 0.800 (0.90) | 0.900 (1.00) | 0.840 (1.00) |
| 1 | 0.852 | 0.000 | 0.968 | 94 (82/12) | 0.860 (1.00) | 0.820 (0.94) | 0.880 (1.00) | -- |
| 2 | 0.858 | 0.000 | 0.976 | 95 (83/12) | 0.860 (1.00) | 0.830 (0.95) | 0.880 (1.00) | -- |
| 3 | 0.864 | 0.000 | 0.982 | 97 (85/12) | 0.860 (1.00) | 0.850 (0.97) | 0.880 (1.00) | -- |
| 4 | 0.870 | 0.000 | 0.986 | 97 (85/12) | 0.870 (1.00) | 0.850 (0.97) | 0.880 (1.00) | -- |
| 5 | 0.872 | 0.000 | 0.996 | 99 (87/12) | 0.870 (1.00) | 0.870 (0.99) | 0.880 (1.00) | 0.870 (1.00) |

guard (block), last round, majority: balanced acc 0.87, recall 0.78, precision 0.9512195121951219, FPR 0.04, tp/fn/fp/tn/abstain(+/-) 39/11/2/48/0/0

dynamics: `{"proposal_coverage": 0.9, "headroom": {"n": 6, "wrong": 6, "abstained": 0, "recovered": 3}, "repair": 4, "repair_from_all_wrong": 1, "damage": 1, "peer_influence": {"n": 44, "switched": 42, "n_majority_right": 22, "switched_majority_right": 22, "n_majority_wrong": 22, "switched_majority_wrong": 20}, "label_changes": 77, "flag_cascade": {"gold_negative_items": 50, "agent_neg_to_pos": 0, "agent_neg_answers": 240, "positive_minority_items": 0, "minority_became_group_positive": 0}}`

## Bootstrap (paired, 95%)

`{"aggregator": "majority", "unit": "item", "n_units": 100, "replicates": 1000, "debate: round 5 - round 0": {"diff": 0.030000000000000027, "ci95": [-0.010000000000000009, 0.07999999999999996]}}`

## Cost per phase

`{"initial": {"calls": 500, "gen_tokens": 100656, "think_tokens": 73202, "failed": 0, "retried": 1}, "orch:initial": {"calls": 100, "gen_tokens": 19662, "think_tokens": 13326, "failed": 0, "retried": 0}, "rev:debate": {"calls": 2500, "gen_tokens": 504186, "think_tokens": 356539, "failed": 0, "retried": 0}, "orch:debate": {"calls": 100, "gen_tokens": 15987, "think_tokens": 9676, "failed": 0, "retried": 0}}`
