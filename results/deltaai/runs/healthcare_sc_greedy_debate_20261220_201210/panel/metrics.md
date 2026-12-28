# Panel run: 100 items, 4 agents, 5 revision round(s)
gold: {'G': 15, 'H': 11, 'J': 13, 'B': 10, 'F': 11, 'C': 7, 'D': 7, 'A': 13, 'E': 9, 'I': 4}; primary aggregator: vote_then_judge

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | vote_then_judge acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|
| 0 | 0.345 | 0.000 | 0.637 | 46 (20/26) | 0.280 (0.84) | 0.280 (0.84) | 0.200 (0.46) |
| 1 | 0.357 | 0.000 | 0.878 | 79 (30/49) | 0.350 (0.96) | 0.350 (0.96) | 0.300 (0.79) |
| 2 | 0.372 | 0.000 | 0.960 | 92 (35/57) | 0.370 (1.00) | 0.370 (1.00) | 0.350 (0.92) |
| 3 | 0.375 | 0.000 | 0.962 | 93 (35/58) | 0.370 (0.98) | 0.370 (0.98) | 0.350 (0.93) |
| 4 | 0.388 | 0.000 | 0.965 | 93 (37/56) | 0.390 (1.00) | 0.390 (1.00) | 0.370 (0.93) |
| 5 | 0.390 | 0.000 | 0.978 | 96 (38/58) | 0.390 (0.99) | 0.390 (1.00) | 0.380 (0.96) |

dynamics: `{"proposal_coverage": 0.54, "headroom": {"n": 26, "wrong": 15, "abstained": 11, "recovered": 11}, "repair": 11, "repair_from_all_wrong": 0, "damage": 0, "peer_influence": {"n": 171, "switched": 109, "n_majority_right": 47, "switched_majority_right": 31, "n_majority_wrong": 124, "switched_majority_wrong": 78}, "label_changes": 168}`

## Bootstrap (paired, 95%)

`{"aggregator": "vote_then_judge", "unit": "item", "n_units": 100, "replicates": 1000, "debate: round 5 - round 0": {"diff": 0.10999999999999999, "ci95": [0.04999999999999999, 0.17000000000000004]}}`

## Cost per phase

`{"initial": {"calls": 400, "gen_tokens": 533019, "think_tokens": 493717, "failed": 0, "retried": 1}, "rev:debate": {"calls": 2000, "gen_tokens": 1339976, "think_tokens": 1146066, "failed": 0, "retried": 0}, "orch:debate": {"calls": 100, "gen_tokens": 71093, "think_tokens": 61412, "failed": 0, "retried": 0}}`
