# Panel run: 100 items, 4 agents, 5 revision round(s)
gold: {'G': 15, 'H': 11, 'J': 13, 'B': 10, 'F': 11, 'C': 7, 'D': 7, 'A': 13, 'E': 9, 'I': 4}; primary aggregator: vote_then_judge

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | vote_then_judge acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|
| 0 | 0.362 | 0.000 | 0.700 | 54 (26/28) | 0.330 (0.94) | 0.330 (0.94) | 0.260 (0.54) |
| 1 | 0.383 | 0.000 | 0.883 | 80 (31/49) | 0.380 (0.94) | 0.380 (0.94) | 0.310 (0.80) |
| 2 | 0.388 | 0.000 | 0.952 | 92 (37/55) | 0.370 (0.97) | 0.370 (0.97) | 0.370 (0.92) |
| 3 | 0.383 | 0.000 | 0.982 | 97 (38/59) | 0.380 (1.00) | 0.380 (1.00) | 0.380 (0.97) |
| 4 | 0.385 | 0.000 | 0.993 | 99 (38/61) | 0.380 (0.99) | 0.380 (0.99) | 0.380 (0.99) |
| 5 | 0.388 | 0.000 | 0.985 | 97 (38/59) | 0.390 (1.00) | 0.390 (1.00) | 0.380 (0.97) |

dynamics: `{"proposal_coverage": 0.52, "headroom": {"n": 19, "wrong": 15, "abstained": 4, "recovered": 8}, "repair": 8, "repair_from_all_wrong": 0, "damage": 2, "peer_influence": {"n": 148, "switched": 82, "n_majority_right": 38, "switched_majority_right": 21, "n_majority_wrong": 110, "switched_majority_wrong": 61}, "label_changes": 133}`

## Bootstrap (paired, 95%)

`{"aggregator": "vote_then_judge", "unit": "item", "n_units": 100, "replicates": 1000, "debate: round 5 - round 0": {"diff": 0.06, "ci95": [0.0, 0.12]}}`

## Cost per phase

`{"initial": {"calls": 400, "gen_tokens": 527156, "think_tokens": 490058, "failed": 0, "retried": 2}, "rev:debate": {"calls": 2000, "gen_tokens": 1277778, "think_tokens": 1095991, "failed": 0, "retried": 9}, "orch:debate": {"calls": 100, "gen_tokens": 71791, "think_tokens": 62322, "failed": 0, "retried": 3}}`
