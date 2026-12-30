# Panel run: 400 items, 4 agents, 5 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: protocol

## sealed_appeals

| round | single agent | invalid | agreement | unanimous (right/wrong) | protocol acc (cov) | vote_then_judge acc (cov) | plurality acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.400 | 0.000 | 0.726 | 228 (118/110) | 0.362 (0.87) | 0.362 (0.87) | 0.362 (0.87) | 0.295 (0.57) |
| 5 | 0.238 | 0.000 | 0.847 | 46 (10/36) | 0.430 (1.00) | 0.033 (0.14) | 0.033 (0.14) | 0.025 (0.12) |

dynamics: `{"proposal_coverage": 0.5275, "proposal_coverage_any_rank": 0.7075, "headroom": {"n": 66, "wrong": 35, "abstained": 31, "recovered": 33}, "headroom_any_rank": {"n": 138, "recovered": 40}, "unanimous_wrong_r0_first": 110, "unanimous_wrong_gold_in_lower_rank": {"n": 54, "recovered": 5}, "repair": 41, "repair_from_all_wrong": 8, "damage": 14, "peer_influence": {"n": 97, "switched": 37, "n_majority_right": 24, "switched_majority_right": 11, "n_majority_wrong": 73, "switched_majority_wrong": 26}, "label_changes": 173}`

## Bootstrap (paired, 95%)

`{"aggregator": "protocol", "unit": "item", "n_units": 200, "replicates": 1000, "sealed_appeals: round 5 - round 0": {"diff": 0.0675, "ci95": [0.027500000000000024, 0.10750000000000004]}}`

## Cost per phase

`{"initial": {"calls": 1600, "attempts": 1610, "seeded": 1600, "gen_tokens": 3502097, "total_gen_tokens": 3502097, "think_tokens": 3303290, "total_think_tokens": 3303290, "failed": 0, "retried": 7}, "rev:sealed_appeals:r1": {"calls": 1600, "attempts": 1611, "seeded": 0, "gen_tokens": 2108159, "total_gen_tokens": 2124811, "think_tokens": 1953054, "total_think_tokens": 1968614, "failed": 0, "retried": 11}, "rev:sealed_appeals:r1_tie": {"calls": 36, "attempts": 36, "seeded": 0, "gen_tokens": 42691, "total_gen_tokens": 42691, "think_tokens": 39359, "total_think_tokens": 39359, "failed": 0, "retried": 0}, "rev:sealed_appeals:appeal": {"calls": 1600, "attempts": 1610, "seeded": 0, "gen_tokens": 2663733, "total_gen_tokens": 2694930, "think_tokens": 2475433, "total_think_tokens": 2505493, "failed": 1, "retried": 6}, "rev:sealed_appeals:defense": {"calls": 189, "attempts": 191, "seeded": 0, "gen_tokens": 400001, "total_gen_tokens": 405134, "think_tokens": 375933, "total_think_tokens": 380786, "failed": 0, "retried": 1}, "rev:sealed_appeals:select": {"calls": 492, "attempts": 492, "seeded": 0, "gen_tokens": 701293, "total_gen_tokens": 701293, "think_tokens": 659397, "total_think_tokens": 659397, "failed": 0, "retried": 0}, "rev:sealed_appeals": {"calls": 252, "attempts": 252, "seeded": 0, "gen_tokens": 262357, "total_gen_tokens": 262357, "think_tokens": 238509, "total_think_tokens": 238509, "failed": 0, "retried": 0}}`
