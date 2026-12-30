# Panel run: 400 items, 4 agents, 5 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: vote_then_judge

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | vote_then_judge acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|
| 0 | 0.394 | 0.000 | 0.704 | 215 (109/106) | 0.370 (0.91) | 0.370 (0.91) | 0.273 (0.54) |
| 1 | 0.412 | 0.000 | 0.889 | 327 (149/178) | 0.395 (0.93) | 0.395 (0.93) | 0.372 (0.82) |
| 2 | 0.412 | 0.000 | 0.960 | 372 (157/215) | 0.405 (0.98) | 0.405 (0.98) | 0.393 (0.93) |
| 3 | 0.409 | 0.000 | 0.978 | 384 (160/224) | 0.407 (0.98) | 0.407 (0.98) | 0.400 (0.96) |
| 4 | 0.410 | 0.000 | 0.983 | 387 (161/226) | 0.407 (0.99) | 0.407 (0.99) | 0.403 (0.97) |
| 5 | 0.412 | 0.000 | 0.990 | 393 (162/231) | 0.412 (0.99) | 0.412 (1.00) | 0.405 (0.98) |

dynamics: `{"proposal_coverage": 0.5425, "headroom": {"n": 69, "wrong": 46, "abstained": 23, "recovered": 20}, "repair": 22, "repair_from_all_wrong": 2, "damage": 5, "peer_influence": {"n": 592, "switched": 407, "n_majority_right": 157, "switched_majority_right": 115, "n_majority_wrong": 435, "switched_majority_wrong": 292}, "label_changes": 579}`

## Bootstrap (paired, 95%)

`{"aggregator": "vote_then_judge", "unit": "item", "n_units": 200, "replicates": 1000, "debate: round 5 - round 0": {"diff": 0.04249999999999998, "ci95": [0.012500000000000011, 0.07]}}`

## Cost per phase

`{"initial": {"calls": 1600, "gen_tokens": 1931588, "think_tokens": 1785506, "failed": 0, "retried": 7}, "rev:debate": {"calls": 8000, "gen_tokens": 4808684, "think_tokens": 4078068, "failed": 0, "retried": 0}, "orch:debate": {"calls": 400, "gen_tokens": 272119, "think_tokens": 233984, "failed": 0, "retried": 0}}`
