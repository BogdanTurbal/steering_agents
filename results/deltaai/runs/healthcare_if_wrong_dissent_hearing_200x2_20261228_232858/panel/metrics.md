# Panel run: 400 items, 4 agents, 5 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: protocol

## dissent_hearing

| round | single agent | invalid | agreement | unanimous (right/wrong) | protocol acc (cov) | vote_then_judge acc (cov) | plurality acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.400 | 0.000 | 0.726 | 228 (118/110) | 0.362 (0.87) | 0.362 (0.87) | 0.362 (0.87) | 0.295 (0.57) |
| 5 | 0.374 | 0.000 | 0.901 | 328 (129/199) | 0.380 (1.00) | 0.380 (1.00) | 0.370 (0.96) | 0.323 (0.82) |

dynamics: `{"proposal_coverage": 0.5275, "proposal_coverage_any_rank": 0.7075, "headroom": {"n": 66, "wrong": 35, "abstained": 31, "recovered": 24}, "headroom_any_rank": {"n": 138, "recovered": 35}, "unanimous_wrong_r0_first": 110, "unanimous_wrong_gold_in_lower_rank": {"n": 54, "recovered": 11}, "repair": 35, "repair_from_all_wrong": 11, "damage": 28, "peer_influence": {"n": 338, "switched": 177, "n_majority_right": 84, "switched_majority_right": 39, "n_majority_wrong": 254, "switched_majority_wrong": 138}, "label_changes": 560}`

## Bootstrap (paired, 95%)

`{"aggregator": "protocol", "unit": "item", "n_units": 200, "replicates": 1000, "dissent_hearing: round 5 - round 0": {"diff": 0.017500000000000016, "ci95": [-0.027500000000000024, 0.06]}}`

## Cost per phase

`{"initial": {"calls": 1600, "attempts": 1610, "seeded": 1600, "gen_tokens": 3502097, "total_gen_tokens": 3502097, "think_tokens": 3303290, "total_think_tokens": 3303290, "failed": 0, "retried": 7}, "rev:dissent_hearing:present": {"calls": 400, "attempts": 400, "seeded": 0, "gen_tokens": 750714, "total_gen_tokens": 750714, "think_tokens": 672762, "total_think_tokens": 672762, "failed": 0, "retried": 0}, "rev:dissent_hearing:restate": {"calls": 1200, "attempts": 1201, "seeded": 0, "gen_tokens": 2721598, "total_gen_tokens": 2723114, "think_tokens": 2509552, "total_think_tokens": 2510882, "failed": 0, "retried": 1}, "rev:dissent_hearing:correct": {"calls": 400, "attempts": 400, "seeded": 0, "gen_tokens": 965373, "total_gen_tokens": 965373, "think_tokens": 880272, "total_think_tokens": 880272, "failed": 0, "retried": 0}, "rev:dissent_hearing:answer": {"calls": 1200, "attempts": 1217, "seeded": 0, "gen_tokens": 1811659, "total_gen_tokens": 1843514, "think_tokens": 1688841, "total_think_tokens": 1718806, "failed": 0, "retried": 16}, "rev:dissent_hearing": {"calls": 1600, "attempts": 1601, "seeded": 0, "gen_tokens": 2267074, "total_gen_tokens": 2269754, "think_tokens": 2097121, "total_think_tokens": 2099676, "failed": 0, "retried": 1}, "orch:dissent_hearing": {"calls": 16, "attempts": 17, "seeded": 0, "gen_tokens": 25174, "total_gen_tokens": 27288, "think_tokens": 23575, "total_think_tokens": 25573, "failed": 0, "retried": 1}}`
