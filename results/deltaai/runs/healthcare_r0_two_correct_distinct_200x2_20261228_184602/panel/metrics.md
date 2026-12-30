# Panel run: 400 items, 4 agents, 5 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: vote_then_judge

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | vote_then_judge acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|
| 0 | 0.370 | 0.000 | 0.695 | 207 (97/110) | 0.352 (0.88) | 0.352 (0.88) | 0.242 (0.52) |
| 1 | 0.415 | 0.000 | 0.764 | 244 (127/117) | 0.390 (0.90) | 0.390 (0.90) | 0.318 (0.61) |
| 2 | 0.431 | 0.000 | 0.919 | 342 (156/186) | 0.425 (0.97) | 0.425 (0.97) | 0.390 (0.85) |
| 3 | 0.434 | 0.000 | 0.958 | 370 (167/203) | 0.425 (0.99) | 0.425 (0.99) | 0.417 (0.93) |
| 4 | 0.431 | 0.000 | 0.976 | 382 (169/213) | 0.422 (0.99) | 0.422 (0.99) | 0.422 (0.95) |
| 5 | 0.431 | 0.000 | 0.985 | 389 (170/219) | 0.430 (0.99) | 0.430 (1.00) | 0.425 (0.97) |

dynamics: `{"proposal_coverage": 0.5125, "headroom": {"n": 64, "wrong": 40, "abstained": 24, "recovered": 28}, "repair": 57, "repair_from_all_wrong": 29, "damage": 26, "peer_influence": {"n": 831, "switched": 467, "n_majority_right": 218, "switched_majority_right": 140, "n_majority_wrong": 613, "switched_majority_wrong": 327}, "label_changes": 1087}`

## Bootstrap (paired, 95%)

`{"aggregator": "vote_then_judge", "unit": "item", "n_units": 200, "replicates": 1000, "debate: round 5 - round 0": {"diff": 0.07750000000000001, "ci95": [0.02749999999999997, 0.13]}}`

## Cost per phase

`{"initial": {"calls": 1600, "gen_tokens": 3142118, "think_tokens": 2964993, "failed": 0, "retried": 4}, "rev:debate": {"calls": 8000, "gen_tokens": 6339801, "think_tokens": 5592240, "failed": 0, "retried": 10}, "orch:debate": {"calls": 400, "gen_tokens": 269190, "think_tokens": 231167, "failed": 0, "retried": 0}}`
