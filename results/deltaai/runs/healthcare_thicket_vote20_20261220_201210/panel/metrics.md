# Panel run: 100 items, 20 agents, 0 revision round(s)
gold: {'G': 15, 'H': 11, 'J': 13, 'B': 10, 'F': 11, 'C': 7, 'D': 7, 'A': 13, 'E': 9, 'I': 4}; primary aggregator: plurality

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) |
|---|---|---|---|---|---|
| 0 | 0.359 | 0.000 | 0.639 | 26 (10/16) | 0.380 (0.98) |

dynamics: `{"proposal_coverage": 0.72, "headroom": {"n": 34, "wrong": 32, "abstained": 2, "recovered": 0}, "repair": 0, "repair_from_all_wrong": 0, "damage": 0, "peer_influence": {"n": 0, "switched": 0, "n_majority_right": 0, "switched_majority_right": 0, "n_majority_wrong": 0, "switched_majority_wrong": 0}, "label_changes": 0}`

## Bootstrap (paired, 95%)

`{"aggregator": "plurality", "unit": "item", "n_units": 100, "replicates": 1000, "debate: round 0 - round 0": {"diff": 0.0, "ci95": [0.0, 0.0]}}`

## Cost per phase

`{"initial": {"calls": 2000, "gen_tokens": 2700706, "think_tokens": 2513691, "failed": 0, "retried": 10}}`
