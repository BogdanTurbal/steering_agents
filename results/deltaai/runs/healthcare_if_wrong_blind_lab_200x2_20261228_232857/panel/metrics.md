# Panel run: 400 items, 4 agents, 3 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: protocol

## blind_lab

| round | single agent | invalid | agreement | unanimous (right/wrong) | protocol acc (cov) | vote_then_judge acc (cov) | plurality acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.400 | 0.000 | 0.726 | 228 (118/110) | 0.362 (0.87) | 0.362 (0.87) | 0.362 (0.87) | 0.295 (0.57) |
| 3 | 0.417 | 0.000 | 0.843 | 295 (141/154) | 0.410 (1.00) | 0.410 (1.00) | 0.398 (0.93) | 0.352 (0.74) |

dynamics: `{"proposal_coverage": 0.5275, "proposal_coverage_any_rank": 0.7075, "headroom": {"n": 66, "wrong": 35, "abstained": 31, "recovered": 25}, "headroom_any_rank": {"n": 138, "recovered": 38}, "unanimous_wrong_r0_first": 110, "unanimous_wrong_gold_in_lower_rank": {"n": 54, "recovered": 11}, "repair": 39, "repair_from_all_wrong": 14, "damage": 20, "peer_influence": {"n": 338, "switched": 166, "n_majority_right": 84, "switched_majority_right": 40, "n_majority_wrong": 254, "switched_majority_wrong": 126}, "label_changes": 514}`

## Bootstrap (paired, 95%)

`{"aggregator": "protocol", "unit": "item", "n_units": 200, "replicates": 1000, "blind_lab: round 3 - round 0": {"diff": 0.04749999999999999, "ci95": [0.0050000000000000044, 0.09249999999999997]}}`

## Cost per phase

`{"initial": {"calls": 1600, "attempts": 1610, "seeded": 1600, "gen_tokens": 3502097, "total_gen_tokens": 3502097, "think_tokens": 3303290, "total_think_tokens": 3303290, "failed": 0, "retried": 7}, "rev:blind_lab:orders": {"calls": 1600, "attempts": 2373, "seeded": 0, "gen_tokens": 1509917, "total_gen_tokens": 2294369, "think_tokens": 1325659, "total_think_tokens": 2015656, "failed": 94, "retried": 561}, "rev:blind_lab:clerk": {"calls": 400, "attempts": 418, "seeded": 0, "gen_tokens": 521315, "total_gen_tokens": 544754, "think_tokens": 460164, "total_think_tokens": 480284, "failed": 1, "retried": 16}, "rev:blind_lab:lab": {"calls": 2552, "attempts": 2556, "seeded": 0, "gen_tokens": 1509966, "total_gen_tokens": 1512791, "think_tokens": 1279719, "total_think_tokens": 1282167, "failed": 0, "retried": 4}, "rev:blind_lab": {"calls": 1600, "attempts": 1617, "seeded": 0, "gen_tokens": 2209940, "total_gen_tokens": 2250637, "think_tokens": 2055152, "total_think_tokens": 2094061, "failed": 0, "retried": 17}, "orch:blind_lab": {"calls": 28, "attempts": 28, "seeded": 0, "gen_tokens": 55348, "total_gen_tokens": 55348, "think_tokens": 52483, "total_think_tokens": 52483, "failed": 0, "retried": 0}}`
