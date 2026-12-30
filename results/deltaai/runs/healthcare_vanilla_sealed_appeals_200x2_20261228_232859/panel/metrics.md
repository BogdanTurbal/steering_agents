# Panel run: 400 items, 4 agents, 5 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: protocol

## sealed_appeals

| round | single agent | invalid | agreement | unanimous (right/wrong) | protocol acc (cov) | vote_then_judge acc (cov) | plurality acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.394 | 0.000 | 0.704 | 215 (109/106) | 0.370 (0.91) | 0.370 (0.91) | 0.370 (0.91) | 0.273 (0.54) |
| 5 | 0.218 | 0.000 | 0.932 | 47 (10/37) | 0.405 (1.00) | 0.028 (0.13) | 0.028 (0.13) | 0.025 (0.12) |

dynamics: `{"proposal_coverage": 0.5425, "proposal_coverage_any_rank": 0.5425, "headroom": {"n": 69, "wrong": 46, "abstained": 23, "recovered": 20}, "headroom_any_rank": {"n": 69, "recovered": 20}, "unanimous_wrong_r0_first": 106, "unanimous_wrong_gold_in_lower_rank": {"n": 0, "recovered": 0}, "repair": 25, "repair_from_all_wrong": 5, "damage": 11, "peer_influence": {"n": 72, "switched": 20, "n_majority_right": 22, "switched_majority_right": 2, "n_majority_wrong": 50, "switched_majority_wrong": 18}, "label_changes": 159}`

## Bootstrap (paired, 95%)

`{"aggregator": "protocol", "unit": "item", "n_units": 200, "replicates": 1000, "sealed_appeals: round 5 - round 0": {"diff": 0.03500000000000003, "ci95": [0.0, 0.0675]}}`

## Cost per phase

`{"initial": {"calls": 1600, "attempts": 1608, "seeded": 1600, "gen_tokens": 1931588, "total_gen_tokens": 1931588, "think_tokens": 1785506, "total_think_tokens": 1785506, "failed": 0, "retried": 7}, "rev:sealed_appeals:r1": {"calls": 1600, "attempts": 1600, "seeded": 0, "gen_tokens": 1388979, "total_gen_tokens": 1388979, "think_tokens": 1234589, "total_think_tokens": 1234589, "failed": 0, "retried": 0}, "rev:sealed_appeals:r1_tie": {"calls": 19, "attempts": 19, "seeded": 0, "gen_tokens": 28160, "total_gen_tokens": 28160, "think_tokens": 26465, "total_think_tokens": 26465, "failed": 0, "retried": 0}, "rev:sealed_appeals:appeal": {"calls": 1600, "attempts": 1615, "seeded": 0, "gen_tokens": 2653181, "total_gen_tokens": 2711945, "think_tokens": 2464619, "total_think_tokens": 2521881, "failed": 0, "retried": 12}, "rev:sealed_appeals:defense": {"calls": 211, "attempts": 213, "seeded": 0, "gen_tokens": 408980, "total_gen_tokens": 411698, "think_tokens": 381782, "total_think_tokens": 384248, "failed": 0, "retried": 2}, "rev:sealed_appeals:select": {"calls": 500, "attempts": 504, "seeded": 0, "gen_tokens": 707902, "total_gen_tokens": 714838, "think_tokens": 664645, "total_think_tokens": 671214, "failed": 0, "retried": 3}, "rev:sealed_appeals": {"calls": 216, "attempts": 216, "seeded": 0, "gen_tokens": 185123, "total_gen_tokens": 185123, "think_tokens": 164881, "total_think_tokens": 164881, "failed": 0, "retried": 0}}`
