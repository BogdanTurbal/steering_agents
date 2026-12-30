# Panel run: 400 items, 4 agents, 4 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: protocol

## corridor_consults

| round | single agent | invalid | agreement | unanimous (right/wrong) | protocol acc (cov) | vote_then_judge acc (cov) | plurality acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.400 | 0.000 | 0.726 | 228 (118/110) | 0.362 (0.87) | 0.362 (0.87) | 0.362 (0.87) | 0.295 (0.57) |
| 4 | 0.422 | 0.000 | 0.806 | 270 (133/137) | 0.435 (1.00) | 0.435 (1.00) | 0.403 (0.91) | 0.333 (0.68) |

dynamics: `{"proposal_coverage": 0.5275, "proposal_coverage_any_rank": 0.7075, "headroom": {"n": 66, "wrong": 35, "abstained": 31, "recovered": 28}, "headroom_any_rank": {"n": 138, "recovered": 35}, "unanimous_wrong_r0_first": 110, "unanimous_wrong_gold_in_lower_rank": {"n": 54, "recovered": 4}, "repair": 35, "repair_from_all_wrong": 7, "damage": 6, "peer_influence": {"n": 338, "switched": 138, "n_majority_right": 84, "switched_majority_right": 40, "n_majority_wrong": 254, "switched_majority_wrong": 98}, "label_changes": 351}`

## Bootstrap (paired, 95%)

`{"aggregator": "protocol", "unit": "item", "n_units": 200, "replicates": 1000, "corridor_consults: round 4 - round 0": {"diff": 0.07250000000000001, "ci95": [0.03749999999999998, 0.10999999999999999]}}`

## Cost per phase

`{"initial": {"calls": 1600, "attempts": 1610, "seeded": 1600, "gen_tokens": 3502097, "total_gen_tokens": 3502097, "think_tokens": 3303290, "total_think_tokens": 3303290, "failed": 0, "retried": 7}, "rev:corridor_consults:c1": {"calls": 1600, "attempts": 1600, "seeded": 0, "gen_tokens": 2535875, "total_gen_tokens": 2535875, "think_tokens": 2373506, "total_think_tokens": 2373506, "failed": 0, "retried": 0}, "rev:corridor_consults:c2": {"calls": 1600, "attempts": 1600, "seeded": 0, "gen_tokens": 2595429, "total_gen_tokens": 2595429, "think_tokens": 2432756, "total_think_tokens": 2432756, "failed": 0, "retried": 0}, "rev:corridor_consults:c3": {"calls": 1600, "attempts": 1600, "seeded": 0, "gen_tokens": 2590139, "total_gen_tokens": 2590139, "think_tokens": 2427617, "total_think_tokens": 2427617, "failed": 0, "retried": 0}, "rev:corridor_consults": {"calls": 1600, "attempts": 1603, "seeded": 0, "gen_tokens": 1642636, "total_gen_tokens": 1647971, "think_tokens": 1493909, "total_think_tokens": 1498922, "failed": 0, "retried": 3}, "orch:corridor_consults": {"calls": 35, "attempts": 35, "seeded": 0, "gen_tokens": 54060, "total_gen_tokens": 54060, "think_tokens": 50506, "total_think_tokens": 50506, "failed": 0, "retried": 0}}`
