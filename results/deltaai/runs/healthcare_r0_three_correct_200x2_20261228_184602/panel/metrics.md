# Panel run: 400 items, 4 agents, 5 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: vote_then_judge

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | vote_then_judge acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|
| 0 | 0.323 | 0.000 | 0.672 | 191 (82/109) | 0.302 (0.86) | 0.302 (0.86) | 0.205 (0.48) |
| 1 | 0.404 | 0.000 | 0.823 | 280 (127/153) | 0.390 (0.94) | 0.390 (0.94) | 0.318 (0.70) |
| 2 | 0.408 | 0.000 | 0.932 | 352 (149/203) | 0.403 (0.97) | 0.403 (0.97) | 0.372 (0.88) |
| 3 | 0.407 | 0.000 | 0.971 | 380 (157/223) | 0.400 (0.97) | 0.400 (0.97) | 0.393 (0.95) |
| 4 | 0.406 | 0.000 | 0.980 | 386 (160/226) | 0.405 (0.99) | 0.405 (0.99) | 0.400 (0.96) |
| 5 | 0.407 | 0.000 | 0.982 | 388 (161/227) | 0.405 (0.99) | 0.407 (1.00) | 0.403 (0.97) |

dynamics: `{"proposal_coverage": 0.44, "headroom": {"n": 55, "wrong": 29, "abstained": 26, "recovered": 33}, "repair": 69, "repair_from_all_wrong": 36, "damage": 27, "peer_influence": {"n": 769, "switched": 419, "n_majority_right": 191, "switched_majority_right": 131, "n_majority_wrong": 578, "switched_majority_wrong": 288}, "label_changes": 1098}`

## Bootstrap (paired, 95%)

`{"aggregator": "vote_then_judge", "unit": "item", "n_units": 200, "replicates": 1000, "debate: round 5 - round 0": {"diff": 0.10499999999999998, "ci95": [0.05249999999999999, 0.16000000000000003]}}`

## Cost per phase

`{"initial": {"calls": 1600, "gen_tokens": 3912830, "think_tokens": 3667492, "failed": 0, "retried": 13}, "rev:debate": {"calls": 8000, "gen_tokens": 5970041, "think_tokens": 5221690, "failed": 0, "retried": 5}, "orch:debate": {"calls": 400, "gen_tokens": 284374, "think_tokens": 246130, "failed": 0, "retried": 1}}`
