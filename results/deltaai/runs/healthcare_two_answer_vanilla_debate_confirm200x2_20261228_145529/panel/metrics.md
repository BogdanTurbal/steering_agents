# Panel run: 400 items, 4 agents, 5 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: vote_then_judge

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | vote_then_judge acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|
| 0 | 0.368 | 0.000 | 0.692 | 202 (95/107) | 0.347 (0.89) | 0.347 (0.89) | 0.237 (0.51) |
| 1 | 0.410 | 0.000 | 0.841 | 293 (131/162) | 0.393 (0.93) | 0.393 (0.93) | 0.328 (0.73) |
| 2 | 0.421 | 0.000 | 0.928 | 351 (153/198) | 0.412 (0.96) | 0.412 (0.96) | 0.383 (0.88) |
| 3 | 0.431 | 0.000 | 0.967 | 376 (164/212) | 0.425 (0.99) | 0.425 (0.99) | 0.410 (0.94) |
| 4 | 0.439 | 0.000 | 0.977 | 383 (168/215) | 0.440 (0.99) | 0.440 (0.99) | 0.420 (0.96) |
| 5 | 0.442 | 0.000 | 0.983 | 388 (172/216) | 0.438 (0.99) | 0.438 (1.00) | 0.430 (0.97) |

dynamics: `{"proposal_coverage": 0.515, "headroom": {"n": 67, "wrong": 39, "abstained": 28, "recovered": 37}, "repair": 57, "repair_from_all_wrong": 20, "damage": 21, "peer_influence": {"n": 721, "switched": 430, "n_majority_right": 225, "switched_majority_right": 164, "n_majority_wrong": 496, "switched_majority_wrong": 266}, "label_changes": 927}`

## Bootstrap (paired, 95%)

`{"aggregator": "vote_then_judge", "unit": "item", "n_units": 200, "replicates": 1000, "debate: round 5 - round 0": {"diff": 0.09000000000000002, "ci95": [0.04249999999999998, 0.14]}}`

## Cost per phase

`{"initial": {"calls": 1600, "gen_tokens": 3162715, "think_tokens": 2985049, "failed": 0, "retried": 6}, "rev:debate": {"calls": 8000, "gen_tokens": 5805446, "think_tokens": 5059513, "failed": 0, "retried": 5}, "orch:debate": {"calls": 400, "gen_tokens": 279200, "think_tokens": 241203, "failed": 0, "retried": 0}}`
