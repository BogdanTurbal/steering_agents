# Panel run: 400 items, 4 agents, 5 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: vote_then_judge

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | vote_then_judge acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|
| 0 | 0.369 | 0.000 | 0.673 | 189 (89/100) | 0.362 (0.88) | 0.362 (0.88) | 0.223 (0.47) |
| 1 | 0.393 | 0.000 | 0.858 | 301 (132/169) | 0.372 (0.95) | 0.372 (0.95) | 0.330 (0.75) |
| 2 | 0.389 | 0.000 | 0.951 | 366 (149/217) | 0.378 (0.97) | 0.378 (0.97) | 0.372 (0.92) |
| 3 | 0.395 | 0.000 | 0.964 | 374 (151/223) | 0.388 (0.98) | 0.388 (0.98) | 0.378 (0.94) |
| 4 | 0.398 | 0.000 | 0.972 | 379 (153/226) | 0.395 (0.99) | 0.395 (0.99) | 0.383 (0.95) |
| 5 | 0.401 | 0.000 | 0.982 | 387 (157/230) | 0.398 (0.99) | 0.400 (1.00) | 0.393 (0.97) |

dynamics: `{"proposal_coverage": 0.51, "headroom": {"n": 59, "wrong": 35, "abstained": 24, "recovered": 26}, "repair": 39, "repair_from_all_wrong": 13, "damage": 24, "peer_influence": {"n": 695, "switched": 411, "n_majority_right": 191, "switched_majority_right": 122, "n_majority_wrong": 504, "switched_majority_wrong": 289}, "label_changes": 841}`

## Bootstrap (paired, 95%)

`{"aggregator": "vote_then_judge", "unit": "item", "n_units": 200, "replicates": 1000, "debate: round 5 - round 0": {"diff": 0.03750000000000003, "ci95": [-0.012499999999999956, 0.08499999999999996]}}`

## Cost per phase

`{"initial": {"calls": 1600, "gen_tokens": 3709908, "think_tokens": 3525659, "failed": 0, "retried": 3}, "rev:debate": {"calls": 8000, "gen_tokens": 5751021, "think_tokens": 5012097, "failed": 0, "retried": 7}, "orch:debate": {"calls": 400, "gen_tokens": 278581, "think_tokens": 240736, "failed": 0, "retried": 0}}`
