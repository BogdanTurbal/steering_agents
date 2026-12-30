# Panel run: 400 items, 4 agents, 5 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: vote_then_judge

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | vote_then_judge acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|
| 0 | 0.362 | 0.000 | 0.692 | 204 (94/110) | 0.345 (0.89) | 0.345 (0.89) | 0.235 (0.51) |
| 1 | 0.409 | 0.000 | 0.818 | 273 (129/144) | 0.395 (0.93) | 0.395 (0.93) | 0.323 (0.68) |
| 2 | 0.416 | 0.000 | 0.947 | 363 (156/207) | 0.417 (0.98) | 0.417 (0.98) | 0.390 (0.91) |
| 3 | 0.424 | 0.000 | 0.977 | 384 (165/219) | 0.417 (0.98) | 0.417 (0.98) | 0.412 (0.96) |
| 4 | 0.427 | 0.000 | 0.985 | 389 (167/222) | 0.422 (0.99) | 0.422 (0.99) | 0.417 (0.97) |
| 5 | 0.427 | 0.000 | 0.987 | 390 (168/222) | 0.425 (0.99) | 0.427 (1.00) | 0.420 (0.97) |

dynamics: `{"proposal_coverage": 0.495, "headroom": {"n": 60, "wrong": 35, "abstained": 25, "recovered": 30}, "repair": 53, "repair_from_all_wrong": 23, "damage": 20, "peer_influence": {"n": 686, "switched": 417, "n_majority_right": 201, "switched_majority_right": 141, "n_majority_wrong": 485, "switched_majority_wrong": 276}, "label_changes": 875}`

## Bootstrap (paired, 95%)

`{"aggregator": "vote_then_judge", "unit": "item", "n_units": 200, "replicates": 1000, "debate: round 5 - round 0": {"diff": 0.08250000000000002, "ci95": [0.034999999999999976, 0.13]}}`

## Cost per phase

`{"initial": {"calls": 1600, "gen_tokens": 3093839, "think_tokens": 2916566, "failed": 0, "retried": 5}, "rev:debate": {"calls": 8000, "gen_tokens": 6447792, "think_tokens": 5704358, "failed": 0, "retried": 20}, "orch:debate": {"calls": 400, "gen_tokens": 267729, "think_tokens": 229412, "failed": 0, "retried": 0}}`
