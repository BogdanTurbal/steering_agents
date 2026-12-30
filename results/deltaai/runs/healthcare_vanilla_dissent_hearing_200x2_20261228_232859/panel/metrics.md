# Panel run: 400 items, 4 agents, 5 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: protocol

## dissent_hearing

| round | single agent | invalid | agreement | unanimous (right/wrong) | protocol acc (cov) | vote_then_judge acc (cov) | plurality acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.394 | 0.000 | 0.704 | 215 (109/106) | 0.370 (0.91) | 0.370 (0.91) | 0.370 (0.91) | 0.273 (0.54) |
| 5 | 0.374 | 0.000 | 0.877 | 315 (126/189) | 0.383 (1.00) | 0.383 (1.00) | 0.355 (0.92) | 0.315 (0.79) |

dynamics: `{"proposal_coverage": 0.5425, "proposal_coverage_any_rank": 0.5425, "headroom": {"n": 69, "wrong": 46, "abstained": 23, "recovered": 24}, "headroom_any_rank": {"n": 69, "recovered": 24}, "unanimous_wrong_r0_first": 106, "unanimous_wrong_gold_in_lower_rank": {"n": 0, "recovered": 0}, "repair": 34, "repair_from_all_wrong": 10, "damage": 29, "peer_influence": {"n": 328, "switched": 171, "n_majority_right": 91, "switched_majority_right": 49, "n_majority_wrong": 237, "switched_majority_wrong": 122}, "label_changes": 576}`

## Bootstrap (paired, 95%)

`{"aggregator": "protocol", "unit": "item", "n_units": 200, "replicates": 1000, "dissent_hearing: round 5 - round 0": {"diff": 0.012500000000000011, "ci95": [-0.03249999999999997, 0.05499999999999999]}}`

## Cost per phase

`{"initial": {"calls": 1600, "attempts": 1608, "seeded": 1600, "gen_tokens": 1931588, "total_gen_tokens": 1931588, "think_tokens": 1785506, "total_think_tokens": 1785506, "failed": 0, "retried": 7}, "rev:dissent_hearing:present": {"calls": 400, "attempts": 400, "seeded": 0, "gen_tokens": 904520, "total_gen_tokens": 904520, "think_tokens": 826849, "total_think_tokens": 826849, "failed": 0, "retried": 0}, "rev:dissent_hearing:restate": {"calls": 1200, "attempts": 1201, "seeded": 0, "gen_tokens": 2820082, "total_gen_tokens": 2822809, "think_tokens": 2606255, "total_think_tokens": 2608801, "failed": 0, "retried": 1}, "rev:dissent_hearing:correct": {"calls": 400, "attempts": 401, "seeded": 0, "gen_tokens": 979229, "total_gen_tokens": 980835, "think_tokens": 893427, "total_think_tokens": 894835, "failed": 0, "retried": 1}, "rev:dissent_hearing:answer": {"calls": 1200, "attempts": 1222, "seeded": 0, "gen_tokens": 1850404, "total_gen_tokens": 1893736, "think_tokens": 1725853, "total_think_tokens": 1766803, "failed": 0, "retried": 20}, "rev:dissent_hearing": {"calls": 1600, "attempts": 1604, "seeded": 0, "gen_tokens": 2308372, "total_gen_tokens": 2324694, "think_tokens": 2138322, "total_think_tokens": 2154374, "failed": 0, "retried": 4}, "orch:dissent_hearing": {"calls": 31, "attempts": 31, "seeded": 0, "gen_tokens": 44847, "total_gen_tokens": 44847, "think_tokens": 41728, "total_think_tokens": 41728, "failed": 0, "retried": 0}}`
