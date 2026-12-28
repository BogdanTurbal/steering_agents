# Panel run: 100 items, 4 agents, 5 revision round(s)
gold: {'G': 15, 'H': 11, 'J': 13, 'B': 10, 'F': 11, 'C': 7, 'D': 7, 'A': 13, 'E': 9, 'I': 4}; primary aggregator: vote_then_judge

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | vote_then_judge acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|
| 0 | 0.500 | 0.003 | 0.497 | 20 (20/0) | 0.400 (0.91) | 0.400 (0.91) | 0.210 (0.21) |
| 1 | 0.460 | 0.000 | 0.837 | 74 (37/37) | 0.430 (0.92) | 0.430 (0.92) | 0.370 (0.74) |
| 2 | 0.458 | 0.000 | 0.900 | 83 (41/42) | 0.450 (0.93) | 0.450 (0.93) | 0.410 (0.83) |
| 3 | 0.460 | 0.000 | 0.937 | 89 (43/46) | 0.450 (0.95) | 0.450 (0.95) | 0.430 (0.89) |
| 4 | 0.458 | 0.000 | 0.962 | 93 (44/49) | 0.460 (0.98) | 0.460 (0.98) | 0.440 (0.93) |
| 5 | 0.455 | 0.000 | 0.973 | 95 (44/51) | 0.460 (0.99) | 0.460 (1.00) | 0.440 (0.95) |

dynamics: `{"proposal_coverage": 0.99, "headroom": {"n": 59, "wrong": 50, "abstained": 9, "recovered": 11}, "repair": 11, "repair_from_all_wrong": 0, "damage": 5, "peer_influence": {"n": 258, "switched": 178, "n_majority_right": 81, "switched_majority_right": 60, "n_majority_wrong": 177, "switched_majority_wrong": 118}, "label_changes": 248}`

## Bootstrap (paired, 95%)

`{"aggregator": "vote_then_judge", "unit": "item", "n_units": 100, "replicates": 1000, "debate: round 5 - round 0": {"diff": 0.06, "ci95": [-0.020000000000000018, 0.14]}}`

## Cost per phase

`{"initial": {"calls": 400, "gen_tokens": 514974, "think_tokens": 477509, "failed": 1, "retried": 3}, "rev:debate": {"calls": 2000, "gen_tokens": 1541618, "think_tokens": 1355681, "failed": 0, "retried": 0}, "orch:debate": {"calls": 100, "gen_tokens": 76774, "think_tokens": 67183, "failed": 0, "retried": 0}}`
