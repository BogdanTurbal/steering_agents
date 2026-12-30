# Panel run: 400 items, 4 agents, 4 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: protocol

## corridor_consults

| round | single agent | invalid | agreement | unanimous (right/wrong) | protocol acc (cov) | vote_then_judge acc (cov) | plurality acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.394 | 0.000 | 0.704 | 215 (109/106) | 0.370 (0.91) | 0.370 (0.91) | 0.370 (0.91) | 0.273 (0.54) |
| 4 | 0.417 | 0.000 | 0.825 | 284 (142/142) | 0.407 (1.00) | 0.407 (1.00) | 0.395 (0.94) | 0.355 (0.71) |

dynamics: `{"proposal_coverage": 0.5425, "proposal_coverage_any_rank": 0.5425, "headroom": {"n": 69, "wrong": 46, "abstained": 23, "recovered": 21}, "headroom_any_rank": {"n": 69, "recovered": 21}, "unanimous_wrong_r0_first": 106, "unanimous_wrong_gold_in_lower_rank": {"n": 0, "recovered": 0}, "repair": 23, "repair_from_all_wrong": 2, "damage": 8, "peer_influence": {"n": 328, "switched": 121, "n_majority_right": 91, "switched_majority_right": 43, "n_majority_wrong": 237, "switched_majority_wrong": 78}, "label_changes": 228}`

## Bootstrap (paired, 95%)

`{"aggregator": "protocol", "unit": "item", "n_units": 200, "replicates": 1000, "corridor_consults: round 4 - round 0": {"diff": 0.03749999999999998, "ci95": [0.007499999999999951, 0.07]}}`

## Cost per phase

`{"initial": {"calls": 1600, "attempts": 1608, "seeded": 1600, "gen_tokens": 1931588, "total_gen_tokens": 1931588, "think_tokens": 1785506, "total_think_tokens": 1785506, "failed": 0, "retried": 7}, "rev:corridor_consults:c1": {"calls": 1600, "attempts": 1602, "seeded": 0, "gen_tokens": 1963551, "total_gen_tokens": 1988127, "think_tokens": 1803028, "total_think_tokens": 1827604, "failed": 0, "retried": 2}, "rev:corridor_consults:c2": {"calls": 1600, "attempts": 1600, "seeded": 0, "gen_tokens": 1992340, "total_gen_tokens": 1992340, "think_tokens": 1831518, "total_think_tokens": 1831518, "failed": 0, "retried": 0}, "rev:corridor_consults:c3": {"calls": 1600, "attempts": 1600, "seeded": 0, "gen_tokens": 1985496, "total_gen_tokens": 1985496, "think_tokens": 1825348, "total_think_tokens": 1825348, "failed": 0, "retried": 0}, "rev:corridor_consults": {"calls": 1600, "attempts": 1601, "seeded": 0, "gen_tokens": 1507159, "total_gen_tokens": 1508113, "think_tokens": 1355801, "total_think_tokens": 1356655, "failed": 0, "retried": 1}, "orch:corridor_consults": {"calls": 26, "attempts": 26, "seeded": 0, "gen_tokens": 37380, "total_gen_tokens": 37380, "think_tokens": 34816, "total_think_tokens": 34816, "failed": 0, "retried": 0}}`
