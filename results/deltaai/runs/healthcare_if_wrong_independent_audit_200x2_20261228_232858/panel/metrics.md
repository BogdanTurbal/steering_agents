# Panel run: 400 items, 4 agents, 2 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: protocol

## independent_audit

| round | single agent | invalid | agreement | unanimous (right/wrong) | protocol acc (cov) | vote_then_judge acc (cov) | plurality acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.400 | 0.000 | 0.726 | 228 (118/110) | 0.362 (0.87) | 0.362 (0.87) | 0.362 (0.87) | 0.295 (0.57) |
| 2 | -- | -- | -- | 0 (0/0) | 0.383 (1.00) | 0.000 (0.00) | 0.000 (0.00) | 0.000 (0.00) |

dynamics: `{"proposal_coverage": 0.5275, "proposal_coverage_any_rank": 0.7075, "headroom": {"n": 66, "wrong": 35, "abstained": 31, "recovered": 29}, "headroom_any_rank": {"n": 138, "recovered": 44}, "unanimous_wrong_r0_first": 110, "unanimous_wrong_gold_in_lower_rank": {"n": 54, "recovered": 13}, "repair": 44, "repair_from_all_wrong": 15, "damage": 36, "peer_influence": {"n": 0, "switched": 0, "n_majority_right": 0, "switched_majority_right": 0, "n_majority_wrong": 0, "switched_majority_wrong": 0}, "label_changes": 0}`

## Bootstrap (paired, 95%)

`{"aggregator": "protocol", "unit": "item", "n_units": 200, "replicates": 1000, "independent_audit: round 2 - round 0": {"diff": 0.020000000000000018, "ci95": [-0.02749999999999997, 0.07250000000000001]}}`

## Cost per phase

`{"initial": {"calls": 1600, "attempts": 1610, "seeded": 1600, "gen_tokens": 3502097, "total_gen_tokens": 3502097, "think_tokens": 3303290, "total_think_tokens": 3303290, "failed": 0, "retried": 7}, "rev:independent_audit:audit": {"calls": 2394, "attempts": 2478, "seeded": 0, "gen_tokens": 4263246, "total_gen_tokens": 4387085, "think_tokens": 4077489, "total_think_tokens": 4192301, "failed": 6, "retried": 68}, "rev:independent_audit:runoff": {"calls": 103, "attempts": 103, "seeded": 0, "gen_tokens": 96923, "total_gen_tokens": 96923, "think_tokens": 87690, "total_think_tokens": 87690, "failed": 0, "retried": 0}}`
