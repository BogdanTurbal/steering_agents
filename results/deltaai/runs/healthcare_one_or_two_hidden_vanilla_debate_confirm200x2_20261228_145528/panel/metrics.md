# Panel run: 400 items, 4 agents, 5 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: vote_then_judge

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | vote_then_judge acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|
| 0 | 0.372 | 0.000 | 0.688 | 206 (99/107) | 0.333 (0.86) | 0.333 (0.86) | 0.247 (0.52) |
| 1 | 0.411 | 0.000 | 0.886 | 321 (144/177) | 0.398 (0.94) | 0.398 (0.94) | 0.360 (0.80) |
| 2 | 0.417 | 0.000 | 0.945 | 361 (156/205) | 0.412 (0.97) | 0.412 (0.97) | 0.390 (0.90) |
| 3 | 0.423 | 0.000 | 0.977 | 383 (163/220) | 0.420 (0.99) | 0.420 (0.99) | 0.407 (0.96) |
| 4 | 0.422 | 0.000 | 0.988 | 391 (167/224) | 0.417 (1.00) | 0.417 (1.00) | 0.417 (0.98) |
| 5 | 0.420 | 0.000 | 0.990 | 392 (166/226) | 0.417 (1.00) | 0.420 (1.00) | 0.415 (0.98) |

dynamics: `{"proposal_coverage": 0.5275, "headroom": {"n": 78, "wrong": 40, "abstained": 38, "recovered": 36}, "repair": 39, "repair_from_all_wrong": 3, "damage": 4, "peer_influence": {"n": 614, "switched": 385, "n_majority_right": 175, "switched_majority_right": 125, "n_majority_wrong": 439, "switched_majority_wrong": 260}, "label_changes": 600}`

## Bootstrap (paired, 95%)

`{"aggregator": "vote_then_judge", "unit": "item", "n_units": 200, "replicates": 1000, "debate: round 5 - round 0": {"diff": 0.08749999999999997, "ci95": [0.04999999999999999, 0.125]}}`

## Cost per phase

`{"initial": {"calls": 1600, "gen_tokens": 2974676, "think_tokens": 2846563, "failed": 0, "retried": 6}, "rev:debate": {"calls": 8000, "gen_tokens": 5356409, "think_tokens": 4619773, "failed": 0, "retried": 4}, "orch:debate": {"calls": 400, "gen_tokens": 264478, "think_tokens": 227030, "failed": 0, "retried": 0}}`
