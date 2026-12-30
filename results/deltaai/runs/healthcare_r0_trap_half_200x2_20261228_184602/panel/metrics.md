# Panel run: 400 items, 4 agents, 5 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: vote_then_judge

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | vote_then_judge acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|
| 0 | 0.406 | 0.000 | 0.666 | 190 (104/86) | 0.378 (0.88) | 0.378 (0.88) | 0.260 (0.47) |
| 1 | 0.437 | 0.000 | 0.862 | 304 (147/157) | 0.417 (0.94) | 0.417 (0.94) | 0.367 (0.76) |
| 2 | 0.435 | 0.000 | 0.943 | 358 (162/196) | 0.427 (0.98) | 0.427 (0.98) | 0.405 (0.90) |
| 3 | 0.434 | 0.000 | 0.968 | 377 (165/212) | 0.430 (0.99) | 0.430 (0.99) | 0.412 (0.94) |
| 4 | 0.433 | 0.000 | 0.980 | 386 (167/219) | 0.430 (0.99) | 0.430 (0.99) | 0.417 (0.96) |
| 5 | 0.432 | 0.000 | 0.985 | 389 (169/220) | 0.427 (0.99) | 0.430 (1.00) | 0.422 (0.97) |

dynamics: `{"proposal_coverage": 0.5625, "headroom": {"n": 74, "wrong": 39, "abstained": 35, "recovered": 33}, "repair": 34, "repair_from_all_wrong": 1, "damage": 13, "peer_influence": {"n": 694, "switched": 455, "n_majority_right": 215, "switched_majority_right": 161, "n_majority_wrong": 479, "switched_majority_wrong": 294}, "label_changes": 710}`

## Bootstrap (paired, 95%)

`{"aggregator": "vote_then_judge", "unit": "item", "n_units": 200, "replicates": 1000, "debate: round 5 - round 0": {"diff": 0.05249999999999999, "ci95": [0.014999999999999958, 0.09499999999999997]}}`

## Cost per phase

`{"initial": {"calls": 1600, "gen_tokens": 2511360, "think_tokens": 2400651, "failed": 0, "retried": 3}, "rev:debate": {"calls": 8000, "gen_tokens": 5468863, "think_tokens": 4724026, "failed": 0, "retried": 3}, "orch:debate": {"calls": 400, "gen_tokens": 273382, "think_tokens": 235221, "failed": 0, "retried": 2}}`
