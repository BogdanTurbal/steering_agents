# Panel run: 100 items, 4 agents, 5 revision round(s)
gold: {'G': 15, 'H': 11, 'J': 13, 'B': 10, 'F': 11, 'C': 7, 'D': 7, 'A': 13, 'E': 9, 'I': 4}; primary aggregator: vote_then_judge

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | vote_then_judge acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|
| 0 | 0.345 | 0.000 | 0.582 | 39 (16/23) | 0.350 (0.90) | 0.350 (0.90) | 0.160 (0.39) |
| 1 | 0.407 | 0.000 | 0.842 | 72 (33/39) | 0.390 (0.93) | 0.390 (0.93) | 0.330 (0.72) |
| 2 | 0.403 | 0.000 | 0.932 | 89 (37/52) | 0.390 (0.98) | 0.390 (0.98) | 0.370 (0.89) |
| 3 | 0.407 | 0.000 | 0.983 | 97 (40/57) | 0.400 (0.99) | 0.400 (0.99) | 0.400 (0.97) |
| 4 | 0.403 | 0.000 | 0.995 | 99 (40/59) | 0.400 (1.00) | 0.400 (1.00) | 0.400 (0.99) |
| 5 | 0.400 | 0.000 | 0.985 | 97 (39/58) | 0.400 (1.00) | 0.400 (1.00) | 0.390 (0.97) |

dynamics: `{"proposal_coverage": 0.57, "headroom": {"n": 22, "wrong": 16, "abstained": 6, "recovered": 8}, "repair": 9, "repair_from_all_wrong": 1, "damage": 4, "peer_influence": {"n": 183, "switched": 111, "n_majority_right": 59, "switched_majority_right": 38, "n_majority_wrong": 124, "switched_majority_wrong": 73}, "label_changes": 189}`

## Bootstrap (paired, 95%)

`{"aggregator": "vote_then_judge", "unit": "item", "n_units": 100, "replicates": 1000, "debate: round 5 - round 0": {"diff": 0.050000000000000044, "ci95": [-0.020000000000000018, 0.12]}}`

## Cost per phase

`{"initial": {"calls": 400, "gen_tokens": 554545, "think_tokens": 516436, "failed": 0, "retried": 3}, "rev:debate": {"calls": 2000, "gen_tokens": 1370412, "think_tokens": 1184216, "failed": 0, "retried": 0}, "orch:debate": {"calls": 100, "gen_tokens": 73081, "think_tokens": 63413, "failed": 0, "retried": 0}}`
