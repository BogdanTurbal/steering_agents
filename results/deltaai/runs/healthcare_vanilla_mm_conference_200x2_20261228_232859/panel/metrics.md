# Panel run: 400 items, 4 agents, 4 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: protocol

## mm_conference

| round | single agent | invalid | agreement | unanimous (right/wrong) | protocol acc (cov) | vote_then_judge acc (cov) | plurality acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.394 | 0.000 | 0.704 | 215 (109/106) | 0.370 (0.91) | 0.370 (0.91) | 0.370 (0.91) | 0.273 (0.54) |
| 4 | 0.407 | 0.000 | 0.885 | 319 (140/179) | 0.410 (1.00) | 0.410 (1.00) | 0.403 (0.96) | 0.350 (0.80) |

dynamics: `{"proposal_coverage": 0.5425, "proposal_coverage_any_rank": 0.5425, "headroom": {"n": 69, "wrong": 46, "abstained": 23, "recovered": 23}, "headroom_any_rank": {"n": 69, "recovered": 23}, "unanimous_wrong_r0_first": 106, "unanimous_wrong_gold_in_lower_rank": {"n": 0, "recovered": 0}, "repair": 36, "repair_from_all_wrong": 13, "damage": 20, "peer_influence": {"n": 328, "switched": 161, "n_majority_right": 91, "switched_majority_right": 57, "n_majority_wrong": 237, "switched_majority_wrong": 104}, "label_changes": 545}`

## Bootstrap (paired, 95%)

`{"aggregator": "protocol", "unit": "item", "n_units": 200, "replicates": 1000, "mm_conference: round 4 - round 0": {"diff": 0.03999999999999998, "ci95": [-0.0025000000000000022, 0.07999999999999996]}}`

## Cost per phase

`{"initial": {"calls": 1600, "attempts": 1608, "seeded": 1600, "gen_tokens": 1931588, "total_gen_tokens": 1931588, "think_tokens": 1785506, "total_think_tokens": 1785506, "failed": 0, "retried": 7}, "rev:mm_conference:inquest_leader": {"calls": 1600, "attempts": 1602, "seeded": 0, "gen_tokens": 3224846, "total_gen_tokens": 3239543, "think_tokens": 3019049, "total_think_tokens": 3033624, "failed": 0, "retried": 2}, "rev:mm_conference:inquest_rival": {"calls": 1600, "attempts": 1605, "seeded": 0, "gen_tokens": 2429981, "total_gen_tokens": 2471031, "think_tokens": 2225550, "total_think_tokens": 2266340, "failed": 0, "retried": 5}, "rev:mm_conference:compare": {"calls": 1600, "attempts": 1633, "seeded": 0, "gen_tokens": 3266157, "total_gen_tokens": 3352313, "think_tokens": 3055454, "total_think_tokens": 3137183, "failed": 0, "retried": 33}, "rev:mm_conference": {"calls": 1600, "attempts": 1606, "seeded": 0, "gen_tokens": 2045120, "total_gen_tokens": 2053419, "think_tokens": 1893863, "total_think_tokens": 1901547, "failed": 0, "retried": 6}, "orch:mm_conference": {"calls": 16, "attempts": 16, "seeded": 0, "gen_tokens": 24978, "total_gen_tokens": 24978, "think_tokens": 23339, "total_think_tokens": 23339, "failed": 0, "retried": 0}}`
