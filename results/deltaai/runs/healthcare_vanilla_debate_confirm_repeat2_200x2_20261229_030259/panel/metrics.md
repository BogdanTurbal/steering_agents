# Panel run: 400 items, 4 agents, 5 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: vote_then_judge

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | vote_then_judge acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|
| 0 | 0.396 | 0.000 | 0.718 | 223 (110/113) | 0.372 (0.88) | 0.372 (0.88) | 0.275 (0.56) |
| 1 | 0.424 | 0.000 | 0.900 | 333 (152/181) | 0.415 (0.95) | 0.415 (0.95) | 0.380 (0.83) |
| 2 | 0.427 | 0.000 | 0.951 | 366 (161/205) | 0.422 (0.98) | 0.422 (0.98) | 0.403 (0.92) |
| 3 | 0.427 | 0.000 | 0.976 | 382 (166/216) | 0.425 (0.99) | 0.425 (0.99) | 0.415 (0.95) |
| 4 | 0.426 | 0.000 | 0.985 | 389 (169/220) | 0.422 (0.99) | 0.422 (0.99) | 0.422 (0.97) |
| 5 | 0.426 | 0.000 | 0.989 | 392 (169/223) | 0.425 (1.00) | 0.425 (1.00) | 0.422 (0.98) |

dynamics: `{"proposal_coverage": 0.5275, "headroom": {"n": 62, "wrong": 30, "abstained": 32, "recovered": 25}, "repair": 25, "repair_from_all_wrong": 0, "damage": 4, "peer_influence": {"n": 545, "switched": 380, "n_majority_right": 150, "switched_majority_right": 121, "n_majority_wrong": 395, "switched_majority_wrong": 259}, "label_changes": 546}`

## Bootstrap (paired, 95%)

`{"aggregator": "vote_then_judge", "unit": "item", "n_units": 200, "replicates": 1000, "debate: round 5 - round 0": {"diff": 0.05249999999999999, "ci95": [0.025000000000000022, 0.08250000000000002]}}`

## Cost per phase

`{"initial": {"calls": 1600, "gen_tokens": 1892321, "think_tokens": 1745703, "failed": 0, "retried": 6}, "rev:debate": {"calls": 8000, "gen_tokens": 4781163, "think_tokens": 4054973, "failed": 0, "retried": 0}, "orch:debate": {"calls": 400, "gen_tokens": 259587, "think_tokens": 221935, "failed": 0, "retried": 0}}`
