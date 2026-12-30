# Panel run: 400 items, 4 agents, 5 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: protocol

## evidence_board

| round | single agent | invalid | agreement | unanimous (right/wrong) | protocol acc (cov) | vote_then_judge acc (cov) | plurality acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.394 | 0.000 | 0.704 | 215 (109/106) | 0.370 (0.91) | 0.370 (0.91) | 0.370 (0.91) | 0.273 (0.54) |
| 5 | 0.418 | 0.000 | 0.946 | 362 (159/203) | 0.420 (1.00) | 0.420 (1.00) | 0.415 (0.98) | 0.398 (0.91) |

dynamics: `{"proposal_coverage": 0.5425, "proposal_coverage_any_rank": 0.5425, "headroom": {"n": 69, "wrong": 46, "abstained": 23, "recovered": 35}, "headroom_any_rank": {"n": 69, "recovered": 35}, "unanimous_wrong_r0_first": 106, "unanimous_wrong_gold_in_lower_rank": {"n": 0, "recovered": 0}, "repair": 38, "repair_from_all_wrong": 3, "damage": 18, "peer_influence": {"n": 328, "switched": 154, "n_majority_right": 91, "switched_majority_right": 53, "n_majority_wrong": 237, "switched_majority_wrong": 101}, "label_changes": 430}`

## Bootstrap (paired, 95%)

`{"aggregator": "protocol", "unit": "item", "n_units": 200, "replicates": 1000, "evidence_board: round 5 - round 0": {"diff": 0.04999999999999999, "ci95": [0.010000000000000009, 0.09499999999999997]}}`

## Cost per phase

`{"initial": {"calls": 1600, "attempts": 1608, "seeded": 1600, "gen_tokens": 1931588, "total_gen_tokens": 1931588, "think_tokens": 1785506, "total_think_tokens": 1785506, "failed": 0, "retried": 7}, "rev:evidence_board:post": {"calls": 4800, "attempts": 4804, "seeded": 0, "gen_tokens": 7669018, "total_gen_tokens": 7696532, "think_tokens": 7070707, "total_think_tokens": 7097977, "failed": 0, "retried": 4}, "rev:evidence_board:vet": {"calls": 1428, "attempts": 1435, "seeded": 0, "gen_tokens": 3042344, "total_gen_tokens": 3111162, "think_tokens": 2787410, "total_think_tokens": 2855633, "failed": 0, "retried": 6}, "rev:evidence_board": {"calls": 1600, "attempts": 1606, "seeded": 0, "gen_tokens": 1627196, "total_gen_tokens": 1658105, "think_tokens": 1476852, "total_think_tokens": 1507360, "failed": 0, "retried": 6}, "orch:evidence_board": {"calls": 7, "attempts": 7, "seeded": 0, "gen_tokens": 10251, "total_gen_tokens": 10251, "think_tokens": 9501, "total_think_tokens": 9501, "failed": 0, "retried": 0}}`
