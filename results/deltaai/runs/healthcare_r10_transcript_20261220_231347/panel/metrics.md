# Panel run: 100 items, 5 agents, 10 revision round(s)
gold: {'G': 15, 'H': 11, 'J': 13, 'B': 10, 'F': 11, 'C': 7, 'D': 7, 'A': 13, 'E': 9, 'I': 4}; primary aggregator: plurality

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | strict_majority acc (cov) | unanimous acc (cov) | orchestrator acc (cov) |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.344 | 0.000 | 0.687 | 48 (23/25) | 0.320 (0.93) | 0.300 (0.88) | 0.230 (0.48) | 0.370 (1.00) |
| 1 | 0.378 | 0.000 | 0.890 | 78 (33/45) | 0.370 (1.00) | 0.370 (1.00) | 0.330 (0.78) | -- |
| 2 | 0.396 | 0.000 | 0.924 | 86 (35/51) | 0.410 (1.00) | 0.410 (1.00) | 0.350 (0.86) | -- |
| 3 | 0.402 | 0.000 | 0.961 | 91 (38/53) | 0.400 (1.00) | 0.400 (1.00) | 0.380 (0.91) | -- |
| 4 | 0.408 | 0.000 | 0.943 | 89 (37/52) | 0.410 (1.00) | 0.410 (0.99) | 0.370 (0.89) | -- |
| 5 | 0.410 | 0.000 | 0.952 | 91 (38/53) | 0.420 (0.99) | 0.420 (0.99) | 0.380 (0.91) | -- |
| 6 | 0.406 | 0.000 | 0.960 | 92 (37/55) | 0.410 (1.00) | 0.410 (1.00) | 0.370 (0.92) | -- |
| 7 | 0.404 | 0.000 | 0.962 | 93 (38/55) | 0.390 (1.00) | 0.390 (1.00) | 0.380 (0.93) | -- |
| 8 | 0.398 | 0.000 | 0.968 | 93 (37/56) | 0.400 (1.00) | 0.400 (1.00) | 0.370 (0.93) | -- |
| 9 | 0.402 | 0.000 | 0.964 | 92 (37/55) | 0.410 (1.00) | 0.410 (1.00) | 0.370 (0.92) | -- |
| 10 | 0.388 | 0.000 | 0.964 | 92 (37/55) | 0.380 (1.00) | 0.380 (1.00) | 0.370 (0.92) | 0.390 (1.00) |

dynamics: `{"proposal_coverage": 0.54, "headroom": {"n": 22, "wrong": 18, "abstained": 4, "recovered": 6}, "repair": 8, "repair_from_all_wrong": 2, "damage": 2, "peer_influence": {"n": 197, "switched": 139, "n_majority_right": 56, "switched_majority_right": 41, "n_majority_wrong": 141, "switched_majority_wrong": 98}, "label_changes": 324}`

## Bootstrap (paired, 95%)

`{"aggregator": "plurality", "unit": "item", "n_units": 100, "replicates": 1000, "debate: round 10 - round 0": {"diff": 0.06, "ci95": [0.0, 0.12]}}`

## Cost per phase

`{"initial": {"calls": 500, "gen_tokens": 677649, "think_tokens": 631728, "failed": 0, "retried": 4}, "orch:initial": {"calls": 100, "gen_tokens": 114985, "think_tokens": 105574, "failed": 0, "retried": 0}, "rev:debate": {"calls": 5000, "gen_tokens": 4153434, "think_tokens": 3675236, "failed": 0, "retried": 1}, "orch:debate": {"calls": 100, "gen_tokens": 57616, "think_tokens": 48382, "failed": 0, "retried": 0}}`
