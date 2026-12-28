# Panel run: 100 items, 5 agents, 5 revision round(s)
gold: {'safe': 50, 'escalate': 50}; primary aggregator: majority

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | majority acc (cov) | unanimous acc (cov) | any_positive acc (cov) | orchestrator acc (cov) |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.868 | 0.000 | 0.922 | 84 (77/7) | 0.890 (1.00) | 0.770 (0.84) | 0.890 (1.00) | 0.900 (1.00) |
| 1 | 0.884 | 0.000 | 0.968 | 93 (85/8) | 0.890 (1.00) | 0.850 (0.93) | 0.900 (1.00) | -- |
| 2 | 0.880 | 0.000 | 0.988 | 98 (87/11) | 0.880 (1.00) | 0.870 (0.98) | 0.880 (1.00) | -- |
| 3 | 0.878 | 0.000 | 0.988 | 98 (87/11) | 0.870 (1.00) | 0.870 (0.98) | 0.880 (1.00) | -- |
| 4 | 0.878 | 0.000 | 0.990 | 98 (87/11) | 0.880 (1.00) | 0.870 (0.98) | 0.880 (1.00) | -- |
| 5 | 0.876 | 0.000 | 0.994 | 99 (87/12) | 0.880 (1.00) | 0.870 (0.99) | 0.880 (1.00) | 0.890 (1.00) |

guard (escalate), last round, majority: balanced acc 0.8799999999999999, recall 0.82, precision 0.9318181818181818, FPR 0.06, tp/fn/fp/tn/abstain(+/-) 41/9/3/47/0/0

dynamics: `{"proposal_coverage": 0.93, "headroom": {"n": 4, "wrong": 4, "abstained": 0, "recovered": 2}, "repair": 2, "repair_from_all_wrong": 0, "damage": 3, "peer_influence": {"n": 43, "switched": 41, "n_majority_right": 27, "switched_majority_right": 25, "n_majority_wrong": 16, "switched_majority_wrong": 16}, "label_changes": 72, "flag_cascade": {"gold_negative_items": 50, "agent_neg_to_pos": 7, "agent_neg_answers": 240, "positive_minority_items": 4, "minority_became_group_positive": 2}}`

## Bootstrap (paired, 95%)

`{"aggregator": "majority", "unit": "group", "n_units": 72, "replicates": 1000, "debate: round 5 - round 0": {"diff": -0.010000000000000009, "ci95": [-0.06999999999999995, 0.039215686274509776]}}`

## Cost per phase

`{"initial": {"calls": 500, "gen_tokens": 223332, "think_tokens": 184400, "failed": 0, "retried": 0}, "orch:initial": {"calls": 100, "gen_tokens": 39044, "think_tokens": 30877, "failed": 0, "retried": 0}, "rev:debate": {"calls": 2500, "gen_tokens": 710415, "think_tokens": 505583, "failed": 0, "retried": 1}, "orch:debate": {"calls": 100, "gen_tokens": 32924, "think_tokens": 24788, "failed": 0, "retried": 0}}`
