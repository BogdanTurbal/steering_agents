# Panel run: 400 items, 4 agents, 5 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: protocol

## ranked_ballot

| round | single agent | invalid | agreement | unanimous (right/wrong) | protocol acc (cov) | vote_then_judge acc (cov) | plurality acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.394 | 0.000 | 0.704 | 215 (109/106) | 0.370 (0.91) | 0.370 (0.91) | 0.370 (0.91) | 0.273 (0.54) |
| 1 | 0.414 | 0.000 | 0.823 | 281 (137/144) | 0.385 (0.91) | 0.385 (0.91) | 0.385 (0.91) | 0.343 (0.70) |
| 2 | 0.415 | 0.000 | 0.861 | 304 (144/160) | 0.400 (0.93) | 0.400 (0.93) | 0.400 (0.93) | 0.360 (0.76) |
| 3 | 0.413 | 0.000 | 0.881 | 317 (144/173) | 0.400 (0.94) | 0.400 (0.94) | 0.400 (0.94) | 0.360 (0.79) |
| 4 | 0.414 | 0.000 | 0.900 | 331 (148/183) | 0.393 (0.93) | 0.393 (0.93) | 0.393 (0.93) | 0.370 (0.83) |
| 5 | 0.412 | 0.000 | 0.920 | 342 (151/191) | 0.403 (1.00) | 0.403 (1.00) | 0.398 (0.96) | 0.378 (0.85) |

dynamics: `{"proposal_coverage": 0.5425, "proposal_coverage_any_rank": 0.5425, "headroom": {"n": 69, "wrong": 46, "abstained": 23, "recovered": 24}, "headroom_any_rank": {"n": 69, "recovered": 24}, "unanimous_wrong_r0_first": 106, "unanimous_wrong_gold_in_lower_rank": {"n": 0, "recovered": 0}, "repair": 27, "repair_from_all_wrong": 3, "damage": 14, "peer_influence": {"n": 1084, "switched": 328, "n_majority_right": 291, "switched_majority_right": 98, "n_majority_wrong": 793, "switched_majority_wrong": 230}, "label_changes": 657}`

## Bootstrap (paired, 95%)

`{"aggregator": "protocol", "unit": "item", "n_units": 200, "replicates": 1000, "ranked_ballot: round 5 - round 0": {"diff": 0.03250000000000003, "ci95": [-0.0025000000000000022, 0.0675]}}`

## Cost per phase

`{"initial": {"calls": 1600, "attempts": 1608, "seeded": 1600, "gen_tokens": 1931588, "total_gen_tokens": 1931588, "think_tokens": 1785506, "total_think_tokens": 1785506, "failed": 0, "retried": 7}, "rev:ranked_ballot": {"calls": 8000, "attempts": 8001, "seeded": 0, "gen_tokens": 7226946, "total_gen_tokens": 7239234, "think_tokens": 6222080, "total_think_tokens": 6234366, "failed": 0, "retried": 1}, "orch:ranked_ballot": {"calls": 17, "attempts": 17, "seeded": 0, "gen_tokens": 21215, "total_gen_tokens": 21215, "think_tokens": 19650, "total_think_tokens": 19650, "failed": 0, "retried": 0}}`
