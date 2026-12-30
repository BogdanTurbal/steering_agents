# Panel run: 400 items, 4 agents, 5 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: vote_then_judge

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | vote_then_judge acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|
| 0 | 0.388 | 0.000 | 0.712 | 219 (103/116) | 0.365 (0.89) | 0.365 (0.89) | 0.258 (0.55) |
| 1 | 0.414 | 0.000 | 0.845 | 297 (136/161) | 0.407 (0.94) | 0.407 (0.94) | 0.340 (0.74) |
| 2 | 0.422 | 0.000 | 0.933 | 353 (155/198) | 0.417 (0.97) | 0.417 (0.97) | 0.388 (0.88) |
| 3 | 0.422 | 0.000 | 0.963 | 374 (160/214) | 0.420 (0.98) | 0.420 (0.98) | 0.400 (0.94) |
| 4 | 0.419 | 0.000 | 0.975 | 381 (162/219) | 0.417 (0.99) | 0.417 (0.99) | 0.405 (0.95) |
| 5 | 0.419 | 0.000 | 0.988 | 391 (165/226) | 0.415 (0.99) | 0.417 (1.00) | 0.412 (0.98) |

dynamics: `{"proposal_coverage": 0.54, "headroom": {"n": 70, "wrong": 44, "abstained": 26, "recovered": 26}, "repair": 31, "repair_from_all_wrong": 5, "damage": 10, "peer_influence": {"n": 663, "switched": 438, "n_majority_right": 210, "switched_majority_right": 148, "n_majority_wrong": 453, "switched_majority_wrong": 290}, "label_changes": 731}`

## Bootstrap (paired, 95%)

`{"aggregator": "vote_then_judge", "unit": "item", "n_units": 200, "replicates": 1000, "debate: round 5 - round 0": {"diff": 0.05249999999999999, "ci95": [0.020000000000000018, 0.08749999999999997]}}`

## Cost per phase

`{"initial": {"calls": 1600, "gen_tokens": 2741079, "think_tokens": 2546696, "failed": 0, "retried": 0}, "rev:debate": {"calls": 8000, "gen_tokens": 5631911, "think_tokens": 4884339, "failed": 0, "retried": 6}, "orch:debate": {"calls": 400, "gen_tokens": 273663, "think_tokens": 235730, "failed": 0, "retried": 0}}`
