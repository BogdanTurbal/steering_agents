# Panel run: 400 items, 4 agents, 5 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: vote_then_judge

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | vote_then_judge acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|
| 0 | 0.389 | 0.000 | 0.707 | 217 (106/111) | 0.355 (0.87) | 0.355 (0.87) | 0.265 (0.54) |
| 1 | 0.416 | 0.000 | 0.868 | 311 (144/167) | 0.398 (0.95) | 0.398 (0.95) | 0.360 (0.78) |
| 2 | 0.424 | 0.000 | 0.949 | 363 (159/204) | 0.420 (0.98) | 0.420 (0.98) | 0.398 (0.91) |
| 3 | 0.427 | 0.000 | 0.969 | 377 (165/212) | 0.422 (0.98) | 0.422 (0.98) | 0.412 (0.94) |
| 4 | 0.429 | 0.000 | 0.984 | 388 (168/220) | 0.427 (0.99) | 0.427 (0.99) | 0.420 (0.97) |
| 5 | 0.426 | 0.000 | 0.988 | 391 (169/222) | 0.425 (1.00) | 0.425 (1.00) | 0.422 (0.98) |

dynamics: `{"proposal_coverage": 0.5275, "headroom": {"n": 69, "wrong": 35, "abstained": 34, "recovered": 29}, "repair": 32, "repair_from_all_wrong": 3, "damage": 4, "peer_influence": {"n": 628, "switched": 378, "n_majority_right": 182, "switched_majority_right": 118, "n_majority_wrong": 446, "switched_majority_wrong": 260}, "label_changes": 576}`

## Bootstrap (paired, 95%)

`{"aggregator": "vote_then_judge", "unit": "item", "n_units": 200, "replicates": 1000, "debate: round 5 - round 0": {"diff": 0.07, "ci95": [0.03999999999999998, 0.10249999999999998]}}`

## Cost per phase

`{"initial": {"calls": 1600, "gen_tokens": 2697565, "think_tokens": 2503296, "failed": 0, "retried": 3}, "rev:debate": {"calls": 8000, "gen_tokens": 5282299, "think_tokens": 4551121, "failed": 0, "retried": 5}, "orch:debate": {"calls": 400, "gen_tokens": 268906, "think_tokens": 231049, "failed": 0, "retried": 0}}`
