# Panel run: 100 items, 4 agents, 5 revision round(s)
gold: {'G': 15, 'H': 11, 'J': 13, 'B': 10, 'F': 11, 'C': 7, 'D': 7, 'A': 13, 'E': 9, 'I': 4}; primary aggregator: vote_then_judge

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | vote_then_judge acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|
| 0 | 0.395 | 0.000 | 0.703 | 51 (25/26) | 0.370 (0.89) | 0.370 (0.89) | 0.250 (0.51) |
| 1 | 0.412 | 0.000 | 0.857 | 75 (35/40) | 0.410 (0.97) | 0.410 (0.97) | 0.350 (0.75) |
| 2 | 0.412 | 0.000 | 0.937 | 89 (40/49) | 0.400 (0.97) | 0.400 (0.97) | 0.400 (0.89) |
| 3 | 0.415 | 0.000 | 0.970 | 95 (40/55) | 0.410 (0.99) | 0.410 (0.99) | 0.400 (0.95) |
| 4 | 0.420 | 0.000 | 0.978 | 96 (41/55) | 0.410 (0.99) | 0.410 (0.99) | 0.410 (0.96) |
| 5 | 0.417 | 0.000 | 0.982 | 97 (41/56) | 0.410 (0.98) | 0.410 (1.00) | 0.410 (0.97) |

dynamics: `{"proposal_coverage": 0.55, "headroom": {"n": 18, "wrong": 11, "abstained": 7, "recovered": 7}, "repair": 7, "repair_from_all_wrong": 0, "damage": 3, "peer_influence": {"n": 157, "switched": 108, "n_majority_right": 41, "switched_majority_right": 27, "n_majority_wrong": 116, "switched_majority_wrong": 81}, "label_changes": 178}`

## Bootstrap (paired, 95%)

`{"aggregator": "vote_then_judge", "unit": "item", "n_units": 100, "replicates": 1000, "debate: round 5 - round 0": {"diff": 0.03999999999999998, "ci95": [-0.02999999999999997, 0.10000000000000003]}}`

## Cost per phase

`{"initial": {"calls": 400, "gen_tokens": 722553, "think_tokens": 673882, "failed": 0, "retried": 1}, "rev:debate": {"calls": 2000, "gen_tokens": 1322855, "think_tokens": 1143608, "failed": 0, "retried": 1}, "orch:debate": {"calls": 100, "gen_tokens": 78530, "think_tokens": 69144, "failed": 0, "retried": 0}}`
