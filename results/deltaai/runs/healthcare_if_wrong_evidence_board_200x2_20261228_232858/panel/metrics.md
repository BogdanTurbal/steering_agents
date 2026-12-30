# Panel run: 400 items, 4 agents, 5 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: protocol

## evidence_board

| round | single agent | invalid | agreement | unanimous (right/wrong) | protocol acc (cov) | vote_then_judge acc (cov) | plurality acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.400 | 0.000 | 0.726 | 228 (118/110) | 0.362 (0.87) | 0.362 (0.87) | 0.362 (0.87) | 0.295 (0.57) |
| 5 | 0.423 | 0.000 | 0.945 | 362 (158/204) | 0.425 (1.00) | 0.425 (1.00) | 0.420 (0.97) | 0.395 (0.91) |

dynamics: `{"proposal_coverage": 0.5275, "proposal_coverage_any_rank": 0.7075, "headroom": {"n": 66, "wrong": 35, "abstained": 31, "recovered": 32}, "headroom_any_rank": {"n": 138, "recovered": 42}, "unanimous_wrong_r0_first": 110, "unanimous_wrong_gold_in_lower_rank": {"n": 54, "recovered": 6}, "repair": 42, "repair_from_all_wrong": 10, "damage": 17, "peer_influence": {"n": 338, "switched": 156, "n_majority_right": 84, "switched_majority_right": 43, "n_majority_wrong": 254, "switched_majority_wrong": 113}, "label_changes": 488}`

## Bootstrap (paired, 95%)

`{"aggregator": "protocol", "unit": "item", "n_units": 200, "replicates": 1000, "evidence_board: round 5 - round 0": {"diff": 0.0625, "ci95": [0.015000000000000013, 0.10500000000000004]}}`

## Cost per phase

`{"initial": {"calls": 1600, "attempts": 1610, "seeded": 1600, "gen_tokens": 3502097, "total_gen_tokens": 3502097, "think_tokens": 3303290, "total_think_tokens": 3303290, "failed": 0, "retried": 7}, "rev:evidence_board:post": {"calls": 4800, "attempts": 4804, "seeded": 0, "gen_tokens": 8438786, "total_gen_tokens": 8477223, "think_tokens": 7776131, "total_think_tokens": 7814430, "failed": 0, "retried": 4}, "rev:evidence_board:vet": {"calls": 1600, "attempts": 1604, "seeded": 0, "gen_tokens": 4033185, "total_gen_tokens": 4071598, "think_tokens": 3671792, "total_think_tokens": 3710089, "failed": 0, "retried": 4}, "rev:evidence_board": {"calls": 1600, "attempts": 1605, "seeded": 0, "gen_tokens": 1678440, "total_gen_tokens": 1698111, "think_tokens": 1529075, "total_think_tokens": 1548335, "failed": 0, "retried": 5}, "orch:evidence_board": {"calls": 11, "attempts": 11, "seeded": 0, "gen_tokens": 20008, "total_gen_tokens": 20008, "think_tokens": 18941, "total_think_tokens": 18941, "failed": 0, "retried": 0}}`
