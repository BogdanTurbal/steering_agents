# Panel run: 400 items, 4 agents, 5 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: protocol

## ranked_ballot

| round | single agent | invalid | agreement | unanimous (right/wrong) | protocol acc (cov) | vote_then_judge acc (cov) | plurality acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.400 | 0.000 | 0.726 | 228 (118/110) | 0.362 (0.87) | 0.362 (0.87) | 0.362 (0.87) | 0.295 (0.57) |
| 1 | 0.409 | 0.000 | 0.784 | 257 (127/130) | 0.378 (0.89) | 0.378 (0.89) | 0.378 (0.89) | 0.318 (0.64) |
| 2 | 0.414 | 0.000 | 0.826 | 281 (133/148) | 0.407 (0.93) | 0.407 (0.93) | 0.407 (0.93) | 0.333 (0.70) |
| 3 | 0.416 | 0.000 | 0.863 | 305 (141/164) | 0.400 (0.94) | 0.400 (0.94) | 0.400 (0.94) | 0.352 (0.76) |
| 4 | 0.419 | 0.000 | 0.884 | 320 (147/173) | 0.407 (0.95) | 0.407 (0.95) | 0.407 (0.95) | 0.367 (0.80) |
| 5 | 0.421 | 0.000 | 0.910 | 335 (153/182) | 0.420 (1.00) | 0.417 (1.00) | 0.407 (0.94) | 0.383 (0.84) |

dynamics: `{"proposal_coverage": 0.5275, "proposal_coverage_any_rank": 0.7075, "headroom": {"n": 66, "wrong": 35, "abstained": 31, "recovered": 31}, "headroom_any_rank": {"n": 138, "recovered": 39}, "unanimous_wrong_r0_first": 110, "unanimous_wrong_gold_in_lower_rank": {"n": 54, "recovered": 5}, "repair": 39, "repair_from_all_wrong": 8, "damage": 16, "peer_influence": {"n": 1161, "switched": 345, "n_majority_right": 305, "switched_majority_right": 102, "n_majority_wrong": 856, "switched_majority_wrong": 243}, "label_changes": 763}`

## Bootstrap (paired, 95%)

`{"aggregator": "protocol", "unit": "item", "n_units": 200, "replicates": 1000, "ranked_ballot: round 5 - round 0": {"diff": 0.057499999999999996, "ci95": [0.01749999999999996, 0.10249999999999998]}}`

## Cost per phase

`{"initial": {"calls": 1600, "attempts": 1610, "seeded": 1600, "gen_tokens": 3502097, "total_gen_tokens": 3502097, "think_tokens": 3303290, "total_think_tokens": 3303290, "failed": 0, "retried": 7}, "rev:ranked_ballot": {"calls": 8000, "attempts": 8000, "seeded": 0, "gen_tokens": 7602313, "total_gen_tokens": 7602313, "think_tokens": 6587713, "total_think_tokens": 6587713, "failed": 0, "retried": 0}, "orch:ranked_ballot": {"calls": 21, "attempts": 21, "seeded": 0, "gen_tokens": 19614, "total_gen_tokens": 19614, "think_tokens": 17783, "total_think_tokens": 17783, "failed": 0, "retried": 0}}`
