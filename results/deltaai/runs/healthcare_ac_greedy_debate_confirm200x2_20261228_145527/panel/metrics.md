# Panel run: 400 items, 4 agents, 5 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: vote_then_judge

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | vote_then_judge acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|
| 0 | 0.362 | 0.000 | 0.626 | 175 (85/90) | 0.350 (0.84) | 0.350 (0.84) | 0.212 (0.44) |
| 1 | 0.399 | 0.000 | 0.841 | 297 (138/159) | 0.388 (0.93) | 0.388 (0.93) | 0.345 (0.74) |
| 2 | 0.399 | 0.000 | 0.912 | 339 (145/194) | 0.395 (0.97) | 0.395 (0.97) | 0.362 (0.85) |
| 3 | 0.401 | 0.000 | 0.947 | 365 (154/211) | 0.393 (0.97) | 0.393 (0.97) | 0.385 (0.91) |
| 4 | 0.396 | 0.000 | 0.960 | 370 (151/219) | 0.395 (0.99) | 0.395 (0.99) | 0.378 (0.93) |
| 5 | 0.398 | 0.000 | 0.968 | 376 (153/223) | 0.395 (0.99) | 0.400 (1.00) | 0.383 (0.94) |

dynamics: `{"proposal_coverage": 0.5325, "headroom": {"n": 73, "wrong": 41, "abstained": 32, "recovered": 27}, "repair": 29, "repair_from_all_wrong": 2, "damage": 9, "peer_influence": {"n": 819, "switched": 496, "n_majority_right": 211, "switched_majority_right": 146, "n_majority_wrong": 608, "switched_majority_wrong": 350}, "label_changes": 750}`

## Bootstrap (paired, 95%)

`{"aggregator": "vote_then_judge", "unit": "item", "n_units": 200, "replicates": 1000, "debate: round 5 - round 0": {"diff": 0.050000000000000044, "ci95": [0.019999999999999962, 0.08499999999999996]}}`

## Cost per phase

`{"initial": {"calls": 1600, "gen_tokens": 1957380, "think_tokens": 1809284, "failed": 0, "retried": 2}, "rev:debate": {"calls": 8000, "gen_tokens": 6003870, "think_tokens": 5246066, "failed": 0, "retried": 3}, "orch:debate": {"calls": 400, "gen_tokens": 279706, "think_tokens": 241484, "failed": 0, "retried": 1}}`
