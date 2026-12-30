# Panel run: 400 items, 4 agents, 5 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: vote_then_judge

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | vote_then_judge acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|
| 0 | 0.396 | 0.000 | 0.719 | 221 (112/109) | 0.390 (0.90) | 0.390 (0.90) | 0.280 (0.55) |
| 1 | 0.414 | 0.000 | 0.899 | 330 (149/181) | 0.410 (0.96) | 0.410 (0.96) | 0.372 (0.82) |
| 2 | 0.412 | 0.000 | 0.976 | 383 (162/221) | 0.407 (0.99) | 0.407 (0.99) | 0.405 (0.96) |
| 3 | 0.411 | 0.000 | 0.984 | 389 (161/228) | 0.405 (0.98) | 0.405 (0.98) | 0.403 (0.97) |
| 4 | 0.417 | 0.000 | 0.985 | 389 (164/225) | 0.415 (0.99) | 0.415 (0.99) | 0.410 (0.97) |
| 5 | 0.417 | 0.000 | 0.992 | 394 (165/229) | 0.417 (1.00) | 0.420 (1.00) | 0.412 (0.98) |

dynamics: `{"proposal_coverage": 0.515, "headroom": {"n": 50, "wrong": 32, "abstained": 18, "recovered": 16}, "repair": 18, "repair_from_all_wrong": 2, "damage": 6, "peer_influence": {"n": 497, "switched": 314, "n_majority_right": 141, "switched_majority_right": 93, "n_majority_wrong": 356, "switched_majority_wrong": 221}, "label_changes": 487}`

## Bootstrap (paired, 95%)

`{"aggregator": "vote_then_judge", "unit": "item", "n_units": 200, "replicates": 1000, "debate: round 5 - round 0": {"diff": 0.02999999999999997, "ci95": [0.0050000000000000044, 0.05499999999999999]}}`

## Cost per phase

`{"initial": {"calls": 1600, "gen_tokens": 2272721, "think_tokens": 2112491, "failed": 0, "retried": 0}, "rev:debate": {"calls": 8000, "gen_tokens": 5085192, "think_tokens": 4354253, "failed": 0, "retried": 5}, "orch:debate": {"calls": 400, "gen_tokens": 269107, "think_tokens": 231382, "failed": 0, "retried": 0}}`
