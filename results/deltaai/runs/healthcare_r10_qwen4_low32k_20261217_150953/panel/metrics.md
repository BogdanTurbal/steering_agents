# Panel run: 100 items, 5 agents, 10 revision round(s)
gold: {'G': 15, 'H': 11, 'J': 13, 'B': 10, 'F': 11, 'C': 7, 'D': 7, 'A': 13, 'E': 9, 'I': 4}; primary aggregator: plurality

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | strict_majority acc (cov) | unanimous acc (cov) | orchestrator acc (cov) |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.434 | 0.004 | 0.745 | 57 (31/26) | 0.440 (0.95) | 0.410 (0.88) | 0.320 (0.58) | 0.450 (1.00) |
| 1 | 0.460 | 0.000 | 0.897 | 80 (41/39) | 0.440 (0.99) | 0.440 (0.99) | 0.410 (0.80) | -- |
| 2 | 0.464 | 0.000 | 0.952 | 91 (43/48) | 0.470 (1.00) | 0.470 (1.00) | 0.430 (0.91) | -- |
| 3 | 0.472 | 0.000 | 0.966 | 93 (45/48) | 0.460 (1.00) | 0.460 (1.00) | 0.450 (0.93) | -- |
| 4 | 0.464 | 0.000 | 0.976 | 96 (44/52) | 0.480 (1.00) | 0.480 (1.00) | 0.440 (0.96) | -- |
| 5 | 0.470 | 0.000 | 0.964 | 92 (43/49) | 0.480 (1.00) | 0.480 (1.00) | 0.430 (0.92) | -- |
| 6 | 0.478 | 0.000 | 0.970 | 94 (45/49) | 0.480 (1.00) | 0.480 (1.00) | 0.450 (0.94) | -- |
| 7 | 0.484 | 0.000 | 0.984 | 97 (47/50) | 0.490 (1.00) | 0.490 (1.00) | 0.470 (0.97) | -- |
| 8 | 0.486 | 0.000 | 0.986 | 97 (47/50) | 0.490 (1.00) | 0.490 (1.00) | 0.470 (0.97) | -- |
| 9 | 0.486 | 0.000 | 0.982 | 96 (47/49) | 0.490 (1.00) | 0.490 (1.00) | 0.470 (0.96) | -- |
| 10 | 0.490 | 0.000 | 0.988 | 98 (49/49) | 0.490 (1.00) | 0.490 (1.00) | 0.490 (0.98) | 0.490 (1.00) |

dynamics: `{"proposal_coverage": 0.58, "headroom": {"n": 14, "wrong": 10, "abstained": 4, "recovered": 5}, "repair": 6, "repair_from_all_wrong": 1, "damage": 1, "peer_influence": {"n": 140, "switched": 100, "n_majority_right": 50, "switched_majority_right": 38, "n_majority_wrong": 90, "switched_majority_wrong": 62}, "label_changes": 217}`

## Bootstrap (paired, 95%)

`{"aggregator": "plurality", "unit": "item", "n_units": 100, "replicates": 1000, "debate: round 10 - round 0": {"diff": 0.04999999999999999, "ci95": [0.0, 0.10999999999999999]}}`

## Cost per phase

`{"initial": {"calls": 500, "gen_tokens": 903324, "think_tokens": 856644, "failed": 2, "retried": 8}, "orch:initial": {"calls": 100, "gen_tokens": 137659, "think_tokens": 127583, "failed": 0, "retried": 0}, "rev:debate": {"calls": 5000, "gen_tokens": 3442738, "think_tokens": 2895338, "failed": 0, "retried": 17}, "orch:debate": {"calls": 100, "gen_tokens": 30287, "think_tokens": 19527, "failed": 0, "retried": 0}}`
