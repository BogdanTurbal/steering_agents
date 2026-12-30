# Panel run: 400 items, 4 agents, 3 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: protocol

## blind_lab

| round | single agent | invalid | agreement | unanimous (right/wrong) | protocol acc (cov) | vote_then_judge acc (cov) | plurality acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.394 | 0.000 | 0.704 | 215 (109/106) | 0.370 (0.91) | 0.370 (0.91) | 0.370 (0.91) | 0.273 (0.54) |
| 3 | 0.435 | 0.000 | 0.873 | 311 (156/155) | 0.435 (1.00) | 0.435 (1.00) | 0.425 (0.95) | 0.390 (0.78) |

dynamics: `{"proposal_coverage": 0.5425, "proposal_coverage_any_rank": 0.5425, "headroom": {"n": 69, "wrong": 46, "abstained": 23, "recovered": 34}, "headroom_any_rank": {"n": 69, "recovered": 34}, "unanimous_wrong_r0_first": 106, "unanimous_wrong_gold_in_lower_rank": {"n": 0, "recovered": 0}, "repair": 38, "repair_from_all_wrong": 4, "damage": 12, "peer_influence": {"n": 328, "switched": 186, "n_majority_right": 91, "switched_majority_right": 68, "n_majority_wrong": 237, "switched_majority_wrong": 118}, "label_changes": 422}`

## Bootstrap (paired, 95%)

`{"aggregator": "protocol", "unit": "item", "n_units": 200, "replicates": 1000, "blind_lab: round 3 - round 0": {"diff": 0.065, "ci95": [0.025000000000000022, 0.10500000000000004]}}`

## Cost per phase

`{"initial": {"calls": 1600, "attempts": 1608, "seeded": 1600, "gen_tokens": 1931588, "total_gen_tokens": 1931588, "think_tokens": 1785506, "total_think_tokens": 1785506, "failed": 0, "retried": 7}, "rev:blind_lab:orders": {"calls": 1600, "attempts": 2215, "seeded": 0, "gen_tokens": 1220526, "total_gen_tokens": 1741111, "think_tokens": 1046579, "total_think_tokens": 1495091, "failed": 69, "retried": 462}, "rev:blind_lab:clerk": {"calls": 400, "attempts": 411, "seeded": 0, "gen_tokens": 512297, "total_gen_tokens": 527708, "think_tokens": 453007, "total_think_tokens": 466385, "failed": 0, "retried": 10}, "rev:blind_lab:lab": {"calls": 2590, "attempts": 2591, "seeded": 0, "gen_tokens": 1505522, "total_gen_tokens": 1505836, "think_tokens": 1270279, "total_think_tokens": 1270495, "failed": 0, "retried": 1}, "rev:blind_lab": {"calls": 1600, "attempts": 1611, "seeded": 0, "gen_tokens": 1945728, "total_gen_tokens": 1974972, "think_tokens": 1790971, "total_think_tokens": 1819147, "failed": 0, "retried": 11}, "orch:blind_lab": {"calls": 19, "attempts": 20, "seeded": 0, "gen_tokens": 34864, "total_gen_tokens": 36722, "think_tokens": 32990, "total_think_tokens": 34762, "failed": 0, "retried": 1}}`
