# Panel run: 400 items, 4 agents, 5 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: vote_then_judge

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | vote_then_judge acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|
| 0 | 0.365 | 0.000 | 0.702 | 212 (95/117) | 0.333 (0.88) | 0.333 (0.88) | 0.237 (0.53) |
| 1 | 0.400 | 0.000 | 0.853 | 300 (133/167) | 0.385 (0.93) | 0.385 (0.93) | 0.333 (0.75) |
| 2 | 0.414 | 0.000 | 0.932 | 354 (155/199) | 0.400 (0.95) | 0.400 (0.95) | 0.388 (0.89) |
| 3 | 0.411 | 0.000 | 0.969 | 378 (159/219) | 0.407 (0.98) | 0.407 (0.98) | 0.398 (0.94) |
| 4 | 0.415 | 0.000 | 0.980 | 385 (162/223) | 0.412 (0.99) | 0.412 (0.99) | 0.405 (0.96) |
| 5 | 0.417 | 0.000 | 0.985 | 389 (163/226) | 0.415 (0.99) | 0.420 (1.00) | 0.407 (0.97) |

dynamics: `{"proposal_coverage": 0.5125, "headroom": {"n": 72, "wrong": 42, "abstained": 30, "recovered": 32}, "repair": 51, "repair_from_all_wrong": 19, "damage": 16, "peer_influence": {"n": 713, "switched": 432, "n_majority_right": 190, "switched_majority_right": 126, "n_majority_wrong": 523, "switched_majority_wrong": 306}, "label_changes": 885}`

## Bootstrap (paired, 95%)

`{"aggregator": "vote_then_judge", "unit": "item", "n_units": 200, "replicates": 1000, "debate: round 5 - round 0": {"diff": 0.08749999999999997, "ci95": [0.040000000000000036, 0.13749999999999996]}}`

## Cost per phase

`{"initial": {"calls": 1600, "gen_tokens": 3547040, "think_tokens": 3263224, "failed": 0, "retried": 4}, "rev:debate": {"calls": 8000, "gen_tokens": 5626290, "think_tokens": 4875301, "failed": 0, "retried": 7}, "orch:debate": {"calls": 400, "gen_tokens": 265235, "think_tokens": 227163, "failed": 0, "retried": 0}}`
