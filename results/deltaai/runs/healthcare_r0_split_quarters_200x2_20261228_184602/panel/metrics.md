# Panel run: 400 items, 4 agents, 5 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: vote_then_judge

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | vote_then_judge acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|
| 0 | 0.174 | 0.000 | 0.000 | 0 (0/0) | 0.000 (0.00) | 0.000 (0.00) | 0.000 (0.00) |
| 1 | 0.391 | 0.000 | 0.814 | 273 (129/144) | 0.370 (0.93) | 0.370 (0.93) | 0.323 (0.68) |
| 2 | 0.398 | 0.000 | 0.936 | 353 (148/205) | 0.395 (0.98) | 0.395 (0.98) | 0.370 (0.88) |
| 3 | 0.399 | 0.000 | 0.968 | 378 (155/223) | 0.393 (0.97) | 0.393 (0.97) | 0.388 (0.94) |
| 4 | 0.400 | 0.000 | 0.981 | 387 (157/230) | 0.398 (0.99) | 0.398 (0.99) | 0.393 (0.97) |
| 5 | 0.402 | 0.000 | 0.984 | 388 (159/229) | 0.398 (0.99) | 0.400 (1.00) | 0.398 (0.97) |

dynamics: `{"proposal_coverage": 0.6975, "headroom": {"n": 279, "wrong": 0, "abstained": 279, "recovered": 156}, "repair": 160, "repair_from_all_wrong": 4, "damage": 0, "peer_influence": {"n": 379, "switched": 260, "n_majority_right": 88, "switched_majority_right": 58, "n_majority_wrong": 291, "switched_majority_wrong": 202}, "label_changes": 1579}`

## Bootstrap (paired, 95%)

`{"aggregator": "vote_then_judge", "unit": "item", "n_units": 200, "replicates": 1000, "debate: round 5 - round 0": {"diff": 0.4, "ci95": [0.3325, 0.4625]}}`

## Cost per phase

`{"initial": {"calls": 1600, "gen_tokens": 1745364, "think_tokens": 1625341, "failed": 0, "retried": 0}, "rev:debate": {"calls": 8000, "gen_tokens": 5828613, "think_tokens": 5075299, "failed": 0, "retried": 1}, "orch:debate": {"calls": 400, "gen_tokens": 282962, "think_tokens": 244415, "failed": 0, "retried": 1}}`
