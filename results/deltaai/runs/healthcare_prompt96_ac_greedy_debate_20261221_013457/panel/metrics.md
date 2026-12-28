# Panel run: 100 items, 4 agents, 5 revision round(s)
gold: {'G': 15, 'H': 11, 'J': 13, 'B': 10, 'F': 11, 'C': 7, 'D': 7, 'A': 13, 'E': 9, 'I': 4}; primary aggregator: vote_then_judge

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | vote_then_judge acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|
| 0 | 0.365 | 0.000 | 0.670 | 47 (23/24) | 0.330 (0.85) | 0.330 (0.85) | 0.230 (0.47) |
| 1 | 0.383 | 0.000 | 0.863 | 78 (31/47) | 0.380 (0.94) | 0.380 (0.94) | 0.310 (0.78) |
| 2 | 0.395 | 0.000 | 0.950 | 92 (37/55) | 0.390 (0.98) | 0.390 (0.98) | 0.370 (0.92) |
| 3 | 0.390 | 0.000 | 0.968 | 95 (38/57) | 0.380 (0.98) | 0.380 (0.98) | 0.380 (0.95) |
| 4 | 0.390 | 0.000 | 0.968 | 95 (38/57) | 0.380 (0.98) | 0.380 (0.98) | 0.380 (0.95) |
| 5 | 0.395 | 0.000 | 0.960 | 93 (38/55) | 0.390 (0.97) | 0.390 (1.00) | 0.380 (0.93) |

dynamics: `{"proposal_coverage": 0.54, "headroom": {"n": 21, "wrong": 15, "abstained": 6, "recovered": 7}, "repair": 7, "repair_from_all_wrong": 0, "damage": 1, "peer_influence": {"n": 185, "switched": 111, "n_majority_right": 45, "switched_majority_right": 31, "n_majority_wrong": 140, "switched_majority_wrong": 80}, "label_changes": 160}`

## Bootstrap (paired, 95%)

`{"aggregator": "vote_then_judge", "unit": "item", "n_units": 100, "replicates": 1000, "debate: round 5 - round 0": {"diff": 0.06, "ci95": [0.009999999999999953, 0.12]}}`

## Cost per phase

`{"initial": {"calls": 400, "gen_tokens": 590516, "think_tokens": 552350, "failed": 0, "retried": 5}, "rev:debate": {"calls": 2000, "gen_tokens": 1660995, "think_tokens": 1470917, "failed": 0, "retried": 1}, "orch:debate": {"calls": 100, "gen_tokens": 71508, "think_tokens": 61759, "failed": 0, "retried": 0}}`
