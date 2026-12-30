# Panel run: 400 items, 20 agents, 0 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: plurality

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) |
|---|---|---|---|---|---|
| 0 | 0.387 | 0.000 | 0.714 | 134 (77/57) | 0.390 (0.97) |

dynamics: `{"proposal_coverage": 0.6375, "headroom": {"n": 99, "wrong": 91, "abstained": 8, "recovered": 0}, "repair": 0, "repair_from_all_wrong": 0, "damage": 0, "peer_influence": {"n": 0, "switched": 0, "n_majority_right": 0, "switched_majority_right": 0, "n_majority_wrong": 0, "switched_majority_wrong": 0}, "label_changes": 0}`

## Bootstrap (paired, 95%)

`{"aggregator": "plurality", "unit": "item", "n_units": 200, "replicates": 1000, "debate: round 0 - round 0": {"diff": 0.0, "ci95": [0.0, 0.0]}}`

## Cost per phase

`{"initial": {"calls": 8000, "gen_tokens": 9665884, "think_tokens": 8933795, "failed": 0, "retried": 34}}`
