# Panel run: 400 items, 4 agents, 5 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: vote_then_judge

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | vote_then_judge acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|
| 0 | 0.391 | 0.000 | 0.708 | 218 (108/110) | 0.380 (0.89) | 0.380 (0.89) | 0.270 (0.55) |
| 1 | 0.407 | 0.000 | 0.889 | 325 (145/180) | 0.403 (0.96) | 0.403 (0.96) | 0.362 (0.81) |
| 2 | 0.409 | 0.000 | 0.960 | 371 (157/214) | 0.407 (0.99) | 0.407 (0.99) | 0.393 (0.93) |
| 3 | 0.412 | 0.000 | 0.977 | 384 (161/223) | 0.412 (0.99) | 0.412 (0.99) | 0.403 (0.96) |
| 4 | 0.415 | 0.000 | 0.983 | 388 (162/226) | 0.412 (0.99) | 0.412 (0.99) | 0.405 (0.97) |
| 5 | 0.416 | 0.000 | 0.990 | 393 (163/230) | 0.417 (1.00) | 0.420 (1.00) | 0.407 (0.98) |

dynamics: `{"proposal_coverage": 0.52, "headroom": {"n": 56, "wrong": 33, "abstained": 23, "recovered": 20}, "repair": 23, "repair_from_all_wrong": 3, "damage": 7, "peer_influence": {"n": 568, "switched": 365, "n_majority_right": 148, "switched_majority_right": 105, "n_majority_wrong": 420, "switched_majority_wrong": 260}, "label_changes": 532}`

## Bootstrap (paired, 95%)

`{"aggregator": "vote_then_judge", "unit": "item", "n_units": 200, "replicates": 1000, "debate: round 5 - round 0": {"diff": 0.03999999999999998, "ci95": [0.012499999999999956, 0.0675]}}`

## Cost per phase

`{"initial": {"calls": 1600, "gen_tokens": 2082181, "think_tokens": 1935090, "failed": 0, "retried": 9}, "rev:debate": {"calls": 8000, "gen_tokens": 6012375, "think_tokens": 5261225, "failed": 0, "retried": 5}, "orch:debate": {"calls": 400, "gen_tokens": 271112, "think_tokens": 232597, "failed": 0, "retried": 0}}`
