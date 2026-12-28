# Panel run: 100 items, 4 agents, 5 revision round(s)
gold: {'G': 15, 'H': 11, 'J': 13, 'B': 10, 'F': 11, 'C': 7, 'D': 7, 'A': 13, 'E': 9, 'I': 4}; primary aggregator: vote_then_judge

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | vote_then_judge acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|
| 0 | 0.390 | 0.000 | 0.678 | 49 (22/27) | 0.360 (0.88) | 0.360 (0.88) | 0.220 (0.49) |
| 1 | 0.432 | 0.000 | 0.865 | 77 (36/41) | 0.430 (0.92) | 0.430 (0.92) | 0.360 (0.77) |
| 2 | 0.440 | 0.000 | 0.930 | 88 (42/46) | 0.440 (0.94) | 0.440 (0.94) | 0.420 (0.88) |
| 3 | 0.430 | 0.000 | 0.972 | 95 (43/52) | 0.430 (1.00) | 0.430 (1.00) | 0.430 (0.95) |
| 4 | 0.430 | 0.000 | 0.973 | 95 (43/52) | 0.430 (0.99) | 0.430 (0.99) | 0.430 (0.95) |
| 5 | 0.430 | 0.000 | 0.983 | 97 (43/54) | 0.430 (0.99) | 0.430 (1.00) | 0.430 (0.97) |

dynamics: `{"proposal_coverage": 0.56, "headroom": {"n": 20, "wrong": 10, "abstained": 10, "recovered": 10}, "repair": 10, "repair_from_all_wrong": 0, "damage": 3, "peer_influence": {"n": 184, "switched": 116, "n_majority_right": 53, "switched_majority_right": 39, "n_majority_wrong": 131, "switched_majority_wrong": 77}, "label_changes": 179}`

## Bootstrap (paired, 95%)

`{"aggregator": "vote_then_judge", "unit": "item", "n_units": 100, "replicates": 1000, "debate: round 5 - round 0": {"diff": 0.07, "ci95": [0.0, 0.13999999999999996]}}`

## Cost per phase

`{"initial": {"calls": 400, "gen_tokens": 823782, "think_tokens": 792274, "failed": 0, "retried": 0}, "rev:debate": {"calls": 2000, "gen_tokens": 1477795, "think_tokens": 1293439, "failed": 0, "retried": 0}, "orch:debate": {"calls": 100, "gen_tokens": 69910, "think_tokens": 60311, "failed": 0, "retried": 0}}`
