# Panel run: 400 items, 4 agents, 5 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: vote_then_judge

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | vote_then_judge acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|
| 0 | 0.255 | 0.000 | 0.252 | 0 (0/0) | 0.115 (0.37) | 0.115 (0.37) | 0.000 (0.00) |
| 1 | 0.401 | 0.000 | 0.836 | 287 (138/149) | 0.385 (0.92) | 0.385 (0.92) | 0.345 (0.72) |
| 2 | 0.410 | 0.000 | 0.933 | 354 (153/201) | 0.405 (0.96) | 0.405 (0.96) | 0.383 (0.89) |
| 3 | 0.420 | 0.000 | 0.965 | 375 (161/214) | 0.415 (0.98) | 0.415 (0.98) | 0.403 (0.94) |
| 4 | 0.417 | 0.000 | 0.979 | 384 (163/221) | 0.415 (0.99) | 0.415 (0.99) | 0.407 (0.96) |
| 5 | 0.416 | 0.000 | 0.987 | 390 (164/226) | 0.415 (0.99) | 0.415 (1.00) | 0.410 (0.97) |

dynamics: `{"proposal_coverage": 0.59, "headroom": {"n": 190, "wrong": 48, "abstained": 142, "recovered": 121}, "repair": 127, "repair_from_all_wrong": 6, "damage": 7, "peer_influence": {"n": 1581, "switched": 886, "n_majority_right": 419, "switched_majority_right": 331, "n_majority_wrong": 1162, "switched_majority_wrong": 555}, "label_changes": 1254}`

## Bootstrap (paired, 95%)

`{"aggregator": "vote_then_judge", "unit": "item", "n_units": 200, "replicates": 1000, "debate: round 5 - round 0": {"diff": 0.3, "ci95": [0.23750000000000002, 0.35500000000000004]}}`

## Cost per phase

`{"initial": {"calls": 1600, "gen_tokens": 2053793, "think_tokens": 1931944, "failed": 0, "retried": 0}, "rev:debate": {"calls": 8000, "gen_tokens": 5762568, "think_tokens": 5014528, "failed": 0, "retried": 5}, "orch:debate": {"calls": 400, "gen_tokens": 271648, "think_tokens": 233444, "failed": 0, "retried": 0}}`
