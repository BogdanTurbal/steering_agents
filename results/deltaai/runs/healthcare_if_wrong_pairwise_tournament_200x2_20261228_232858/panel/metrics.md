# Panel run: 400 items, 4 agents, 3 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: protocol

## pairwise_tournament

| round | single agent | invalid | agreement | unanimous (right/wrong) | protocol acc (cov) | vote_then_judge acc (cov) | plurality acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.400 | 0.000 | 0.726 | 228 (118/110) | 0.362 (0.87) | 0.362 (0.87) | 0.362 (0.87) | 0.295 (0.57) |
| 3 | 0.402 | 0.000 | 0.825 | 272 (126/146) | 0.407 (1.00) | 0.407 (1.00) | 0.390 (0.91) | 0.315 (0.68) |

dynamics: `{"proposal_coverage": 0.5275, "proposal_coverage_any_rank": 0.7075, "headroom": {"n": 66, "wrong": 35, "abstained": 31, "recovered": 30}, "headroom_any_rank": {"n": 138, "recovered": 40}, "unanimous_wrong_r0_first": 110, "unanimous_wrong_gold_in_lower_rank": {"n": 54, "recovered": 7}, "repair": 40, "repair_from_all_wrong": 10, "damage": 22, "peer_influence": {"n": 338, "switched": 139, "n_majority_right": 84, "switched_majority_right": 33, "n_majority_wrong": 254, "switched_majority_wrong": 106}, "label_changes": 517}`

## Bootstrap (paired, 95%)

`{"aggregator": "protocol", "unit": "item", "n_units": 200, "replicates": 1000, "pairwise_tournament: round 3 - round 0": {"diff": 0.044999999999999984, "ci95": [-0.0025000000000000022, 0.09249999999999997]}}`

## Cost per phase

`{"initial": {"calls": 1600, "attempts": 1610, "seeded": 1600, "gen_tokens": 3502097, "total_gen_tokens": 3502097, "think_tokens": 3303290, "total_think_tokens": 3303290, "failed": 0, "retried": 7}, "rev:pairwise_tournament:m1": {"calls": 2228, "attempts": 2257, "seeded": 0, "gen_tokens": 2677876, "total_gen_tokens": 2714265, "think_tokens": 2552282, "total_think_tokens": 2586884, "failed": 0, "retried": 26}, "rev:pairwise_tournament:m2": {"calls": 508, "attempts": 510, "seeded": 0, "gen_tokens": 801664, "total_gen_tokens": 804853, "think_tokens": 772544, "total_think_tokens": 775644, "failed": 0, "retried": 2}, "rev:pairwise_tournament": {"calls": 1600, "attempts": 1605, "seeded": 0, "gen_tokens": 1380398, "total_gen_tokens": 1384629, "think_tokens": 1241615, "total_think_tokens": 1245402, "failed": 0, "retried": 5}, "orch:pairwise_tournament": {"calls": 37, "attempts": 38, "seeded": 0, "gen_tokens": 41786, "total_gen_tokens": 44128, "think_tokens": 38179, "total_think_tokens": 40397, "failed": 0, "retried": 1}}`
