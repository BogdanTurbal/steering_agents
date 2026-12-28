# Panel run: 100 items, 5 agents, 10 revision round(s)
gold: {'G': 15, 'H': 11, 'J': 13, 'B': 10, 'F': 11, 'C': 7, 'D': 7, 'A': 13, 'E': 9, 'I': 4}; primary aggregator: plurality

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | strict_majority acc (cov) | unanimous acc (cov) | orchestrator acc (cov) |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.380 | 0.000 | 0.690 | 45 (25/20) | 0.330 (0.93) | 0.330 (0.92) | 0.250 (0.45) | 0.380 (1.00) |
| 1 | 0.374 | 0.000 | 0.897 | 79 (32/47) | 0.370 (0.99) | 0.370 (0.99) | 0.320 (0.79) | -- |
| 2 | 0.372 | 0.000 | 0.963 | 92 (35/57) | 0.370 (1.00) | 0.370 (1.00) | 0.350 (0.92) | -- |
| 3 | 0.378 | 0.000 | 0.966 | 93 (37/56) | 0.380 (1.00) | 0.380 (1.00) | 0.370 (0.93) | -- |
| 4 | 0.382 | 0.000 | 0.984 | 96 (38/58) | 0.380 (1.00) | 0.380 (1.00) | 0.380 (0.96) | -- |
| 5 | 0.380 | 0.000 | 0.994 | 99 (38/61) | 0.380 (1.00) | 0.380 (1.00) | 0.380 (0.99) | -- |
| 6 | 0.384 | 0.000 | 0.978 | 95 (38/57) | 0.380 (1.00) | 0.380 (1.00) | 0.380 (0.95) | -- |
| 7 | 0.384 | 0.000 | 0.974 | 95 (38/57) | 0.380 (1.00) | 0.380 (1.00) | 0.380 (0.95) | -- |
| 8 | 0.380 | 0.000 | 0.990 | 98 (38/60) | 0.380 (1.00) | 0.380 (1.00) | 0.380 (0.98) | -- |
| 9 | 0.380 | 0.000 | 1.000 | 100 (38/62) | 0.380 (1.00) | 0.380 (1.00) | 0.380 (1.00) | -- |
| 10 | 0.378 | 0.000 | 0.983 | 97 (37/60) | 0.380 (1.00) | 0.380 (1.00) | 0.370 (0.97) | 0.380 (1.00) |

dynamics: `{"proposal_coverage": 0.6, "headroom": {"n": 27, "wrong": 20, "abstained": 7, "recovered": 7}, "repair": 7, "repair_from_all_wrong": 0, "damage": 2, "peer_influence": {"n": 140, "switched": 111, "n_majority_right": 23, "switched_majority_right": 19, "n_majority_wrong": 117, "switched_majority_wrong": 92}, "label_changes": 215}`

## Bootstrap (paired, 95%)

`{"aggregator": "plurality", "unit": "item", "n_units": 100, "replicates": 1000, "debate: round 10 - round 0": {"diff": 0.04999999999999999, "ci95": [-0.010000000000000009, 0.10999999999999999]}}`

## Cost per phase

`{"initial": {"calls": 500, "gen_tokens": 712767, "think_tokens": 665749, "failed": 0, "retried": 7}, "orch:initial": {"calls": 100, "gen_tokens": 109993, "think_tokens": 100503, "failed": 0, "retried": 0}, "rev:debate": {"calls": 5000, "gen_tokens": 3118872, "think_tokens": 2651892, "failed": 0, "retried": 3}, "orch:debate": {"calls": 100, "gen_tokens": 62910, "think_tokens": 53608, "failed": 0, "retried": 2}}`
