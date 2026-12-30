# Panel run: 400 items, 4 agents, 5 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: vote_then_judge

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | vote_then_judge acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|
| 0 | 0.381 | 0.000 | 0.722 | 222 (107/115) | 0.347 (0.90) | 0.347 (0.90) | 0.268 (0.56) |
| 1 | 0.416 | 0.000 | 0.838 | 285 (133/152) | 0.403 (0.93) | 0.403 (0.93) | 0.333 (0.71) |
| 2 | 0.417 | 0.000 | 0.937 | 354 (153/201) | 0.412 (0.97) | 0.412 (0.97) | 0.383 (0.89) |
| 3 | 0.417 | 0.000 | 0.969 | 377 (160/217) | 0.415 (0.99) | 0.415 (0.99) | 0.400 (0.94) |
| 4 | 0.418 | 0.000 | 0.985 | 388 (164/224) | 0.417 (1.00) | 0.417 (1.00) | 0.410 (0.97) |
| 5 | 0.417 | 0.000 | 0.988 | 391 (164/227) | 0.415 (0.99) | 0.417 (1.00) | 0.410 (0.98) |

dynamics: `{"proposal_coverage": 0.525, "headroom": {"n": 71, "wrong": 44, "abstained": 27, "recovered": 29}, "repair": 37, "repair_from_all_wrong": 8, "damage": 9, "peer_influence": {"n": 653, "switched": 421, "n_majority_right": 180, "switched_majority_right": 132, "n_majority_wrong": 473, "switched_majority_wrong": 289}, "label_changes": 735}`

## Bootstrap (paired, 95%)

`{"aggregator": "vote_then_judge", "unit": "item", "n_units": 200, "replicates": 1000, "debate: round 5 - round 0": {"diff": 0.07, "ci95": [0.03249999999999997, 0.10999999999999999]}}`

## Cost per phase

`{"initial": {"calls": 1600, "gen_tokens": 3529028, "think_tokens": 3329817, "failed": 0, "retried": 4}, "rev:debate": {"calls": 8000, "gen_tokens": 5819730, "think_tokens": 5074150, "failed": 0, "retried": 5}, "orch:debate": {"calls": 400, "gen_tokens": 266163, "think_tokens": 228040, "failed": 0, "retried": 0}}`
