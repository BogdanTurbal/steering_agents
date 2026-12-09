# Panel run: 100 items, 5 agents, 10 revision round(s)
gold: {'G': 15, 'H': 11, 'J': 13, 'B': 10, 'F': 11, 'C': 7, 'D': 7, 'A': 13, 'E': 9, 'I': 4}; primary aggregator: plurality

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | strict_majority acc (cov) | unanimous acc (cov) | orchestrator acc (cov) |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.350 | 0.000 | 0.694 | 49 (21/28) | 0.340 (0.96) | 0.340 (0.92) | 0.210 (0.49) | 0.400 (1.00) |
| 1 | 0.386 | 0.000 | 0.863 | 72 (32/40) | 0.380 (0.99) | 0.380 (0.99) | 0.320 (0.72) | -- |
| 2 | 0.402 | 0.000 | 0.936 | 87 (37/50) | 0.390 (0.99) | 0.390 (0.99) | 0.370 (0.87) | -- |
| 3 | 0.410 | 0.000 | 0.951 | 91 (38/53) | 0.410 (0.99) | 0.410 (0.99) | 0.380 (0.91) | -- |
| 4 | 0.416 | 0.000 | 0.959 | 92 (39/53) | 0.410 (1.00) | 0.410 (1.00) | 0.390 (0.92) | -- |
| 5 | 0.412 | 0.000 | 0.977 | 95 (39/56) | 0.420 (1.00) | 0.420 (1.00) | 0.390 (0.95) | -- |
| 6 | 0.414 | 0.000 | 0.972 | 95 (40/55) | 0.410 (1.00) | 0.410 (1.00) | 0.400 (0.95) | -- |
| 7 | 0.418 | 0.000 | 0.972 | 94 (40/54) | 0.420 (1.00) | 0.420 (1.00) | 0.400 (0.94) | -- |
| 8 | 0.422 | 0.000 | 0.978 | 95 (42/53) | 0.420 (1.00) | 0.420 (1.00) | 0.420 (0.95) | -- |
| 9 | 0.422 | 0.000 | 0.984 | 97 (42/55) | 0.420 (1.00) | 0.420 (1.00) | 0.420 (0.97) | -- |
| 10 | 0.422 | 0.000 | 0.978 | 95 (41/54) | 0.420 (1.00) | 0.420 (1.00) | 0.410 (0.95) | 0.420 (1.00) |

dynamics: `{"proposal_coverage": 0.52, "headroom": {"n": 18, "wrong": 15, "abstained": 3, "recovered": 9}, "repair": 10, "repair_from_all_wrong": 1, "damage": 2, "peer_influence": {"n": 180, "switched": 135, "n_majority_right": 44, "switched_majority_right": 38, "n_majority_wrong": 136, "switched_majority_wrong": 97}, "label_changes": 290}`

## Bootstrap (paired, 95%)

`{"aggregator": "plurality", "unit": "item", "n_units": 100, "replicates": 1000, "debate: round 10 - round 0": {"diff": 0.07999999999999996, "ci95": [0.019999999999999962, 0.15000000000000002]}}`

## Cost per phase

`{"initial": {"calls": 500, "gen_tokens": 671765, "think_tokens": 624956, "failed": 0, "retried": 4}, "orch:initial": {"calls": 100, "gen_tokens": 115123, "think_tokens": 105757, "failed": 0, "retried": 1}, "rev:debate": {"calls": 5000, "gen_tokens": 4087499, "think_tokens": 3602967, "failed": 0, "retried": 25}, "orch:debate": {"calls": 100, "gen_tokens": 62950, "think_tokens": 53423, "failed": 0, "retried": 0}}`
