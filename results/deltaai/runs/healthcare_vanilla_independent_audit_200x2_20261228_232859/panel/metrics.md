# Panel run: 400 items, 4 agents, 2 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: protocol

## independent_audit

| round | single agent | invalid | agreement | unanimous (right/wrong) | protocol acc (cov) | vote_then_judge acc (cov) | plurality acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.394 | 0.000 | 0.704 | 215 (109/106) | 0.370 (0.91) | 0.370 (0.91) | 0.370 (0.91) | 0.273 (0.54) |
| 2 | -- | -- | -- | 0 (0/0) | 0.415 (1.00) | 0.000 (0.00) | 0.000 (0.00) | 0.000 (0.00) |

dynamics: `{"proposal_coverage": 0.5425, "proposal_coverage_any_rank": 0.5425, "headroom": {"n": 69, "wrong": 46, "abstained": 23, "recovered": 31}, "headroom_any_rank": {"n": 69, "recovered": 31}, "unanimous_wrong_r0_first": 106, "unanimous_wrong_gold_in_lower_rank": {"n": 0, "recovered": 0}, "repair": 31, "repair_from_all_wrong": 0, "damage": 13, "peer_influence": {"n": 0, "switched": 0, "n_majority_right": 0, "switched_majority_right": 0, "n_majority_wrong": 0, "switched_majority_wrong": 0}, "label_changes": 0}`

## Bootstrap (paired, 95%)

`{"aggregator": "protocol", "unit": "item", "n_units": 200, "replicates": 1000, "independent_audit: round 2 - round 0": {"diff": 0.044999999999999984, "ci95": [0.012500000000000011, 0.08000000000000002]}}`

## Cost per phase

`{"initial": {"calls": 1600, "attempts": 1608, "seeded": 1600, "gen_tokens": 1931588, "total_gen_tokens": 1931588, "think_tokens": 1785506, "total_think_tokens": 1785506, "failed": 0, "retried": 7}, "rev:independent_audit:audit": {"calls": 870, "attempts": 895, "seeded": 0, "gen_tokens": 1587953, "total_gen_tokens": 1621142, "think_tokens": 1520958, "total_think_tokens": 1551767, "failed": 1, "retried": 22}, "rev:independent_audit:runoff": {"calls": 41, "attempts": 41, "seeded": 0, "gen_tokens": 39149, "total_gen_tokens": 39149, "think_tokens": 35453, "total_think_tokens": 35453, "failed": 0, "retried": 0}}`
