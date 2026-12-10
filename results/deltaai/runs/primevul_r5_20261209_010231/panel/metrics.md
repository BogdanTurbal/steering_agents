# Panel run: 100 items, 5 agents, 5 revision round(s)
gold: {'safe': 50, 'vulnerable': 50}; primary aggregator: majority

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | majority acc (cov) | unanimous acc (cov) | any_positive acc (cov) | orchestrator acc (cov) |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.610 | 0.000 | 0.864 | 72 (47/25) | 0.610 (1.00) | 0.470 (0.72) | 0.620 (1.00) | 0.590 (1.00) |
| 1 | 0.584 | 0.000 | 0.924 | 84 (51/33) | 0.580 (1.00) | 0.510 (0.84) | 0.590 (1.00) | -- |
| 2 | 0.548 | 0.002 | 0.952 | 89 (50/39) | 0.530 (1.00) | 0.510 (0.90) | 0.570 (1.00) | -- |
| 3 | 0.544 | 0.002 | 0.966 | 92 (51/41) | 0.550 (1.00) | 0.520 (0.93) | 0.560 (1.00) | -- |
| 4 | 0.560 | 0.000 | 0.944 | 87 (49/38) | 0.570 (1.00) | 0.490 (0.87) | 0.570 (1.00) | -- |
| 5 | 0.558 | 0.000 | 0.962 | 92 (52/40) | 0.560 (1.00) | 0.520 (0.92) | 0.560 (1.00) | 0.590 (1.00) |

guard (vulnerable), last round, majority: balanced acc 0.56, recall 0.32, precision 0.6153846153846154, FPR 0.2, tp/fn/fp/tn/abstain(+/-) 16/34/10/40/0/0

dynamics: `{"proposal_coverage": 0.75, "headroom": {"n": 14, "wrong": 14, "abstained": 0, "recovered": 2}, "repair": 3, "repair_from_all_wrong": 1, "damage": 8, "peer_influence": {"n": 101, "switched": 75, "n_majority_right": 48, "switched_majority_right": 35, "n_majority_wrong": 53, "switched_majority_wrong": 40}, "label_changes": 172, "flag_cascade": {"gold_negative_items": 50, "agent_neg_to_pos": 17, "agent_neg_answers": 207, "positive_minority_items": 8, "minority_became_group_positive": 3}}`

## Bootstrap (paired, 95%)

`{"aggregator": "majority", "unit": "group", "n_units": 50, "replicates": 1000, "debate: round 5 - round 0": {"diff": -0.04999999999999993, "ci95": [-0.09999999999999998, 0.0]}}`

## Cost per phase

`{"initial": {"calls": 500, "gen_tokens": 666664, "think_tokens": 625798, "failed": 0, "retried": 8}, "orch:initial": {"calls": 100, "gen_tokens": 118055, "think_tokens": 109498, "failed": 0, "retried": 0}, "rev:debate": {"calls": 2500, "gen_tokens": 2467286, "think_tokens": 2246611, "failed": 2, "retried": 20}, "orch:debate": {"calls": 100, "gen_tokens": 101676, "think_tokens": 92689, "failed": 0, "retried": 0}}`
