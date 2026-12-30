# Panel run: 400 items, 4 agents, 3 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: protocol

## pairwise_tournament

| round | single agent | invalid | agreement | unanimous (right/wrong) | protocol acc (cov) | vote_then_judge acc (cov) | plurality acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.394 | 0.000 | 0.704 | 215 (109/106) | 0.370 (0.91) | 0.370 (0.91) | 0.370 (0.91) | 0.273 (0.54) |
| 3 | 0.407 | 0.000 | 0.868 | 306 (139/167) | 0.403 (1.00) | 0.403 (1.00) | 0.385 (0.91) | 0.347 (0.77) |

dynamics: `{"proposal_coverage": 0.5425, "proposal_coverage_any_rank": 0.5425, "headroom": {"n": 69, "wrong": 46, "abstained": 23, "recovered": 29}, "headroom_any_rank": {"n": 69, "recovered": 29}, "unanimous_wrong_r0_first": 106, "unanimous_wrong_gold_in_lower_rank": {"n": 0, "recovered": 0}, "repair": 34, "repair_from_all_wrong": 5, "damage": 21, "peer_influence": {"n": 328, "switched": 160, "n_majority_right": 91, "switched_majority_right": 41, "n_majority_wrong": 237, "switched_majority_wrong": 119}, "label_changes": 453}`

## Bootstrap (paired, 95%)

`{"aggregator": "protocol", "unit": "item", "n_units": 200, "replicates": 1000, "pairwise_tournament: round 3 - round 0": {"diff": 0.03250000000000003, "ci95": [-0.007500000000000007, 0.07250000000000001]}}`

## Cost per phase

`{"initial": {"calls": 1600, "attempts": 1608, "seeded": 1600, "gen_tokens": 1931588, "total_gen_tokens": 1931588, "think_tokens": 1785506, "total_think_tokens": 1785506, "failed": 0, "retried": 7}, "rev:pairwise_tournament:nominate": {"calls": 860, "attempts": 862, "seeded": 0, "gen_tokens": 896474, "total_gen_tokens": 900296, "think_tokens": 821030, "total_think_tokens": 824687, "failed": 0, "retried": 2}, "rev:pairwise_tournament:m1": {"calls": 1072, "attempts": 1080, "seeded": 0, "gen_tokens": 1180184, "total_gen_tokens": 1190908, "think_tokens": 1119832, "total_think_tokens": 1130104, "failed": 0, "retried": 8}, "rev:pairwise_tournament:m2": {"calls": 216, "attempts": 218, "seeded": 0, "gen_tokens": 316490, "total_gen_tokens": 319417, "think_tokens": 304625, "total_think_tokens": 307433, "failed": 0, "retried": 2}, "rev:pairwise_tournament": {"calls": 1600, "attempts": 1604, "seeded": 0, "gen_tokens": 1206889, "total_gen_tokens": 1210735, "think_tokens": 1068628, "total_think_tokens": 1072125, "failed": 0, "retried": 4}, "orch:pairwise_tournament": {"calls": 36, "attempts": 37, "seeded": 0, "gen_tokens": 41053, "total_gen_tokens": 42269, "think_tokens": 37642, "total_think_tokens": 38753, "failed": 0, "retried": 1}}`
