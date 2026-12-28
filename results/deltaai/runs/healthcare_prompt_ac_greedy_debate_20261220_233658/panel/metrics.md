# Panel run: 100 items, 4 agents, 5 revision round(s)
gold: {'G': 15, 'H': 11, 'J': 13, 'B': 10, 'F': 11, 'C': 7, 'D': 7, 'A': 13, 'E': 9, 'I': 4}; primary aggregator: vote_then_judge

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | vote_then_judge acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|
| 0 | 0.348 | 0.000 | 0.667 | 48 (22/26) | 0.310 (0.84) | 0.310 (0.84) | 0.220 (0.48) |
| 1 | 0.367 | 0.000 | 0.880 | 80 (31/49) | 0.350 (0.94) | 0.350 (0.94) | 0.310 (0.80) |
| 2 | 0.385 | 0.000 | 0.910 | 84 (33/51) | 0.370 (0.96) | 0.370 (0.96) | 0.330 (0.84) |
| 3 | 0.395 | 0.000 | 0.953 | 91 (36/55) | 0.390 (0.99) | 0.390 (0.99) | 0.360 (0.91) |
| 4 | 0.417 | 0.000 | 0.980 | 96 (40/56) | 0.420 (1.00) | 0.420 (1.00) | 0.400 (0.96) |
| 5 | 0.420 | 0.000 | 0.990 | 98 (42/56) | 0.420 (1.00) | 0.420 (1.00) | 0.420 (0.98) |

dynamics: `{"proposal_coverage": 0.51, "headroom": {"n": 20, "wrong": 11, "abstained": 9, "recovered": 11}, "repair": 13, "repair_from_all_wrong": 2, "damage": 2, "peer_influence": {"n": 185, "switched": 114, "n_majority_right": 55, "switched_majority_right": 39, "n_majority_wrong": 130, "switched_majority_wrong": 75}, "label_changes": 175}`

## Bootstrap (paired, 95%)

`{"aggregator": "vote_then_judge", "unit": "item", "n_units": 100, "replicates": 1000, "debate: round 5 - round 0": {"diff": 0.10999999999999999, "ci95": [0.03999999999999998, 0.18999999999999995]}}`

## Cost per phase

`{"initial": {"calls": 400, "gen_tokens": 624930, "think_tokens": 587598, "failed": 0, "retried": 2}, "rev:debate": {"calls": 2000, "gen_tokens": 1679274, "think_tokens": 1489561, "failed": 0, "retried": 3}, "orch:debate": {"calls": 100, "gen_tokens": 69471, "think_tokens": 59923, "failed": 0, "retried": 0}}`
