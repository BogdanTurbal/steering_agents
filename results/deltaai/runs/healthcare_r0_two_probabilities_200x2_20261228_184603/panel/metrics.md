# Panel run: 400 items, 4 agents, 5 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: vote_then_judge

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | vote_then_judge acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|
| 0 | 0.393 | 0.000 | 0.703 | 209 (105/104) | 0.370 (0.90) | 0.370 (0.90) | 0.263 (0.52) |
| 1 | 0.417 | 0.000 | 0.882 | 322 (146/176) | 0.400 (0.93) | 0.400 (0.93) | 0.365 (0.81) |
| 2 | 0.422 | 0.000 | 0.953 | 368 (161/207) | 0.415 (0.97) | 0.415 (0.97) | 0.403 (0.92) |
| 3 | 0.425 | 0.000 | 0.977 | 383 (167/216) | 0.420 (0.99) | 0.420 (0.99) | 0.417 (0.96) |
| 4 | 0.422 | 0.000 | 0.986 | 390 (167/223) | 0.417 (0.99) | 0.417 (0.99) | 0.417 (0.97) |
| 5 | 0.423 | 0.000 | 0.987 | 390 (166/224) | 0.422 (0.99) | 0.425 (1.00) | 0.415 (0.97) |

dynamics: `{"proposal_coverage": 0.54, "headroom": {"n": 68, "wrong": 46, "abstained": 22, "recovered": 23}, "repair": 28, "repair_from_all_wrong": 5, "damage": 6, "peer_influence": {"n": 642, "switched": 405, "n_majority_right": 174, "switched_majority_right": 119, "n_majority_wrong": 468, "switched_majority_wrong": 286}, "label_changes": 599}`

## Bootstrap (paired, 95%)

`{"aggregator": "vote_then_judge", "unit": "item", "n_units": 200, "replicates": 1000, "debate: round 5 - round 0": {"diff": 0.05499999999999999, "ci95": [0.02749999999999997, 0.08500000000000002]}}`

## Cost per phase

`{"initial": {"calls": 1600, "gen_tokens": 2809247, "think_tokens": 2599518, "failed": 0, "retried": 0}, "rev:debate": {"calls": 8000, "gen_tokens": 5295427, "think_tokens": 4556070, "failed": 0, "retried": 1}, "orch:debate": {"calls": 400, "gen_tokens": 267814, "think_tokens": 229727, "failed": 0, "retried": 0}}`
