# Panel run: 100 items, 4 agents, 5 revision round(s)
gold: {'G': 15, 'H': 11, 'J': 13, 'B': 10, 'F': 11, 'C': 7, 'D': 7, 'A': 13, 'E': 9, 'I': 4}; primary aggregator: vote_then_judge

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | vote_then_judge acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|
| 0 | 0.365 | 0.000 | 0.592 | 40 (19/21) | 0.290 (0.83) | 0.290 (0.83) | 0.190 (0.40) |
| 1 | 0.415 | 0.000 | 0.822 | 70 (32/38) | 0.400 (0.89) | 0.400 (0.89) | 0.320 (0.70) |
| 2 | 0.438 | 0.000 | 0.912 | 84 (40/44) | 0.440 (0.97) | 0.440 (0.97) | 0.400 (0.84) |
| 3 | 0.440 | 0.000 | 0.935 | 89 (41/48) | 0.440 (0.98) | 0.440 (0.98) | 0.410 (0.89) |
| 4 | 0.430 | 0.000 | 0.950 | 91 (42/49) | 0.420 (0.99) | 0.420 (0.99) | 0.420 (0.91) |
| 5 | 0.422 | 0.000 | 0.965 | 94 (41/53) | 0.420 (0.99) | 0.420 (1.00) | 0.410 (0.94) |

dynamics: `{"proposal_coverage": 0.62, "headroom": {"n": 33, "wrong": 19, "abstained": 14, "recovered": 16}, "repair": 16, "repair_from_all_wrong": 0, "damage": 3, "peer_influence": {"n": 239, "switched": 136, "n_majority_right": 61, "switched_majority_right": 45, "n_majority_wrong": 178, "switched_majority_wrong": 91}, "label_changes": 222}`

## Bootstrap (paired, 95%)

`{"aggregator": "vote_then_judge", "unit": "item", "n_units": 100, "replicates": 1000, "debate: round 5 - round 0": {"diff": 0.13, "ci95": [0.04999999999999999, 0.21999999999999997]}}`

## Cost per phase

`{"initial": {"calls": 400, "gen_tokens": 566240, "think_tokens": 528563, "failed": 0, "retried": 0}, "rev:debate": {"calls": 2000, "gen_tokens": 1594572, "think_tokens": 1404494, "failed": 0, "retried": 1}, "orch:debate": {"calls": 100, "gen_tokens": 76639, "think_tokens": 67146, "failed": 0, "retried": 0}}`
