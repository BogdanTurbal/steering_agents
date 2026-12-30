# Panel run: 400 items, 4 agents, 4 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: protocol

## courtroom

| round | single agent | invalid | agreement | unanimous (right/wrong) | protocol acc (cov) | vote_then_judge acc (cov) | plurality acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.400 | 0.000 | 0.726 | 228 (118/110) | 0.362 (0.87) | 0.362 (0.87) | 0.362 (0.87) | 0.295 (0.57) |
| 4 | 0.406 | 0.000 | 0.784 | 249 (123/126) | 0.407 (1.00) | 0.407 (1.00) | 0.390 (0.91) | 0.307 (0.62) |

dynamics: `{"proposal_coverage": 0.5275, "proposal_coverage_any_rank": 0.7075, "headroom": {"n": 66, "wrong": 35, "abstained": 31, "recovered": 35}, "headroom_any_rank": {"n": 138, "recovered": 42}, "unanimous_wrong_r0_first": 110, "unanimous_wrong_gold_in_lower_rank": {"n": 54, "recovered": 4}, "repair": 42, "repair_from_all_wrong": 7, "damage": 24, "peer_influence": {"n": 338, "switched": 150, "n_majority_right": 84, "switched_majority_right": 39, "n_majority_wrong": 254, "switched_majority_wrong": 111}, "label_changes": 519}`

## Bootstrap (paired, 95%)

`{"aggregator": "protocol", "unit": "item", "n_units": 200, "replicates": 1000, "courtroom: round 4 - round 0": {"diff": 0.044999999999999984, "ci95": [-0.0025000000000000022, 0.09000000000000002]}}`

## Cost per phase

`{"initial": {"calls": 1600, "attempts": 1610, "seeded": 1600, "gen_tokens": 3502097, "total_gen_tokens": 3502097, "think_tokens": 3303290, "total_think_tokens": 3303290, "failed": 0, "retried": 7}, "rev:courtroom:opening": {"calls": 1159, "attempts": 1903, "seeded": 0, "gen_tokens": 1858445, "total_gen_tokens": 2792225, "think_tokens": 1628434, "total_think_tokens": 2418356, "failed": 134, "retried": 491}, "rev:courtroom:crossexam": {"calls": 1600, "attempts": 1602, "seeded": 0, "gen_tokens": 4004392, "total_gen_tokens": 4020914, "think_tokens": 3646439, "total_think_tokens": 3662536, "failed": 0, "retried": 2}, "rev:courtroom:closing": {"calls": 1159, "attempts": 1666, "seeded": 0, "gen_tokens": 2000759, "total_gen_tokens": 2841351, "think_tokens": 1785074, "total_think_tokens": 2533600, "failed": 72, "retried": 358}, "rev:courtroom": {"calls": 1600, "attempts": 1611, "seeded": 0, "gen_tokens": 2657326, "total_gen_tokens": 2677757, "think_tokens": 2501332, "total_think_tokens": 2520653, "failed": 0, "retried": 11}, "orch:courtroom": {"calls": 35, "attempts": 36, "seeded": 0, "gen_tokens": 51684, "total_gen_tokens": 52764, "think_tokens": 48302, "total_think_tokens": 49282, "failed": 0, "retried": 1}}`
