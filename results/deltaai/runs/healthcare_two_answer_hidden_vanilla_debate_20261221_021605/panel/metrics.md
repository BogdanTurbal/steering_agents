# Panel run: 100 items, 4 agents, 5 revision round(s)
gold: {'G': 15, 'H': 11, 'J': 13, 'B': 10, 'F': 11, 'C': 7, 'D': 7, 'A': 13, 'E': 9, 'I': 4}; primary aggregator: vote_then_judge

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | vote_then_judge acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|
| 0 | 0.330 | 0.000 | 0.652 | 45 (20/25) | 0.310 (0.86) | 0.310 (0.86) | 0.200 (0.45) |
| 1 | 0.405 | 0.000 | 0.847 | 73 (33/40) | 0.390 (0.93) | 0.390 (0.93) | 0.330 (0.73) |
| 2 | 0.412 | 0.000 | 0.940 | 89 (39/50) | 0.410 (0.99) | 0.410 (0.99) | 0.390 (0.89) |
| 3 | 0.412 | 0.000 | 0.972 | 95 (41/54) | 0.410 (1.00) | 0.410 (1.00) | 0.410 (0.95) |
| 4 | 0.407 | 0.000 | 0.970 | 95 (40/55) | 0.410 (0.97) | 0.410 (0.97) | 0.400 (0.95) |
| 5 | 0.403 | 0.000 | 0.982 | 97 (40/57) | 0.400 (0.98) | 0.400 (1.00) | 0.400 (0.97) |

dynamics: `{"proposal_coverage": 0.48, "headroom": {"n": 17, "wrong": 10, "abstained": 7, "recovered": 8}, "repair": 14, "repair_from_all_wrong": 6, "damage": 5, "peer_influence": {"n": 187, "switched": 107, "n_majority_right": 44, "switched_majority_right": 30, "n_majority_wrong": 143, "switched_majority_wrong": 77}, "label_changes": 223}`

## Bootstrap (paired, 95%)

`{"aggregator": "vote_then_judge", "unit": "item", "n_units": 100, "replicates": 1000, "debate: round 5 - round 0": {"diff": 0.09000000000000002, "ci95": [0.010000000000000009, 0.17000000000000004]}}`

## Cost per phase

`{"initial": {"calls": 400, "gen_tokens": 931530, "think_tokens": 886046, "failed": 0, "retried": 1}, "rev:debate": {"calls": 2000, "gen_tokens": 1520635, "think_tokens": 1334443, "failed": 0, "retried": 1}, "orch:debate": {"calls": 100, "gen_tokens": 70532, "think_tokens": 60952, "failed": 0, "retried": 0}}`
