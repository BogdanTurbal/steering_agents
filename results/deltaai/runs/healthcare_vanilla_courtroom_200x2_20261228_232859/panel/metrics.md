# Panel run: 400 items, 4 agents, 4 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: protocol

## courtroom

| round | single agent | invalid | agreement | unanimous (right/wrong) | protocol acc (cov) | vote_then_judge acc (cov) | plurality acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.394 | 0.000 | 0.704 | 215 (109/106) | 0.370 (0.91) | 0.370 (0.91) | 0.370 (0.91) | 0.273 (0.54) |
| 4 | 0.401 | 0.000 | 0.800 | 261 (120/141) | 0.420 (1.00) | 0.420 (1.00) | 0.378 (0.90) | 0.300 (0.65) |

dynamics: `{"proposal_coverage": 0.5425, "proposal_coverage_any_rank": 0.5425, "headroom": {"n": 69, "wrong": 46, "abstained": 23, "recovered": 27}, "headroom_any_rank": {"n": 69, "recovered": 27}, "unanimous_wrong_r0_first": 106, "unanimous_wrong_gold_in_lower_rank": {"n": 0, "recovered": 0}, "repair": 36, "repair_from_all_wrong": 9, "damage": 16, "peer_influence": {"n": 328, "switched": 175, "n_majority_right": 91, "switched_majority_right": 46, "n_majority_wrong": 237, "switched_majority_wrong": 129}, "label_changes": 499}`

## Bootstrap (paired, 95%)

`{"aggregator": "protocol", "unit": "item", "n_units": 200, "replicates": 1000, "courtroom: round 4 - round 0": {"diff": 0.04999999999999999, "ci95": [0.010000000000000009, 0.08999999999999997]}}`

## Cost per phase

`{"initial": {"calls": 1600, "attempts": 1608, "seeded": 1600, "gen_tokens": 1931588, "total_gen_tokens": 1931588, "think_tokens": 1785506, "total_think_tokens": 1785506, "failed": 0, "retried": 7}, "rev:courtroom:nominate": {"calls": 215, "attempts": 215, "seeded": 0, "gen_tokens": 299667, "total_gen_tokens": 299667, "think_tokens": 284865, "total_think_tokens": 284865, "failed": 0, "retried": 0}, "rev:courtroom:opening": {"calls": 865, "attempts": 1392, "seeded": 0, "gen_tokens": 1285975, "total_gen_tokens": 1907030, "think_tokens": 1117315, "total_think_tokens": 1634689, "failed": 99, "retried": 354}, "rev:courtroom:crossexam": {"calls": 1600, "attempts": 1604, "seeded": 0, "gen_tokens": 3409429, "total_gen_tokens": 3419942, "think_tokens": 3145329, "total_think_tokens": 3154998, "failed": 0, "retried": 4}, "rev:courtroom:closing": {"calls": 865, "attempts": 1254, "seeded": 0, "gen_tokens": 1472280, "total_gen_tokens": 2125499, "think_tokens": 1314658, "total_think_tokens": 1897116, "failed": 58, "retried": 273}, "rev:courtroom": {"calls": 1600, "attempts": 1609, "seeded": 0, "gen_tokens": 2545387, "total_gen_tokens": 2564980, "think_tokens": 2389616, "total_think_tokens": 2408279, "failed": 0, "retried": 9}, "orch:courtroom": {"calls": 39, "attempts": 39, "seeded": 0, "gen_tokens": 58957, "total_gen_tokens": 58957, "think_tokens": 55124, "total_think_tokens": 55124, "failed": 0, "retried": 0}}`
