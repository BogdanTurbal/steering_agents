# Panel run: 400 items, 4 agents, 4 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: protocol

## mm_conference

| round | single agent | invalid | agreement | unanimous (right/wrong) | protocol acc (cov) | vote_then_judge acc (cov) | plurality acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.400 | 0.000 | 0.726 | 228 (118/110) | 0.362 (0.87) | 0.362 (0.87) | 0.362 (0.87) | 0.295 (0.57) |
| 4 | 0.377 | 0.000 | 0.869 | 310 (128/182) | 0.385 (1.00) | 0.385 (1.00) | 0.365 (0.94) | 0.320 (0.78) |

dynamics: `{"proposal_coverage": 0.5275, "proposal_coverage_any_rank": 0.7075, "headroom": {"n": 66, "wrong": 35, "abstained": 31, "recovered": 27}, "headroom_any_rank": {"n": 138, "recovered": 37}, "unanimous_wrong_r0_first": 110, "unanimous_wrong_gold_in_lower_rank": {"n": 54, "recovered": 8}, "repair": 41, "repair_from_all_wrong": 14, "damage": 32, "peer_influence": {"n": 338, "switched": 134, "n_majority_right": 84, "switched_majority_right": 34, "n_majority_wrong": 254, "switched_majority_wrong": 100}, "label_changes": 582}`

## Bootstrap (paired, 95%)

`{"aggregator": "protocol", "unit": "item", "n_units": 200, "replicates": 1000, "mm_conference: round 4 - round 0": {"diff": 0.02250000000000002, "ci95": [-0.027500000000000024, 0.07250000000000001]}}`

## Cost per phase

`{"initial": {"calls": 1600, "attempts": 1610, "seeded": 1600, "gen_tokens": 3502097, "total_gen_tokens": 3502097, "think_tokens": 3303290, "total_think_tokens": 3303290, "failed": 0, "retried": 7}, "rev:mm_conference:inquest_leader": {"calls": 1600, "attempts": 1601, "seeded": 0, "gen_tokens": 2792116, "total_gen_tokens": 2793726, "think_tokens": 2583977, "total_think_tokens": 2585450, "failed": 0, "retried": 1}, "rev:mm_conference:inquest_rival": {"calls": 1600, "attempts": 1603, "seeded": 0, "gen_tokens": 2341456, "total_gen_tokens": 2378320, "think_tokens": 2135486, "total_think_tokens": 2172341, "failed": 0, "retried": 3}, "rev:mm_conference:compare": {"calls": 1600, "attempts": 1649, "seeded": 0, "gen_tokens": 3234950, "total_gen_tokens": 3331010, "think_tokens": 3024122, "total_think_tokens": 3113573, "failed": 1, "retried": 45}, "rev:mm_conference": {"calls": 1600, "attempts": 1604, "seeded": 0, "gen_tokens": 2043901, "total_gen_tokens": 2050601, "think_tokens": 1891484, "total_think_tokens": 1897769, "failed": 0, "retried": 4}, "orch:mm_conference": {"calls": 24, "attempts": 24, "seeded": 0, "gen_tokens": 47230, "total_gen_tokens": 47230, "think_tokens": 44722, "total_think_tokens": 44722, "failed": 0, "retried": 0}}`
