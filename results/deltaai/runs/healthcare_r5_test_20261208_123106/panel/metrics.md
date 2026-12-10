# Panel run: 100 items, 5 agents, 5 revision round(s)
gold: {'G': 15, 'H': 11, 'J': 13, 'B': 10, 'F': 11, 'C': 7, 'D': 7, 'A': 13, 'E': 9, 'I': 4}; primary aggregator: plurality

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | strict_majority acc (cov) | unanimous acc (cov) | orchestrator acc (cov) |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.354 | 0.000 | 0.698 | 47 (20/27) | 0.360 (0.93) | 0.360 (0.92) | 0.200 (0.47) | 0.400 (1.00) |
| 1 | 0.396 | 0.000 | 0.905 | 82 (35/47) | 0.400 (0.99) | 0.390 (0.98) | 0.350 (0.82) | -- |
| 2 | 0.410 | 0.000 | 0.933 | 88 (38/50) | 0.400 (0.99) | 0.400 (0.98) | 0.380 (0.88) | -- |
| 3 | 0.416 | 0.000 | 0.945 | 90 (38/52) | 0.420 (1.00) | 0.420 (0.99) | 0.380 (0.90) | -- |
| 4 | 0.428 | 0.000 | 0.980 | 95 (41/54) | 0.430 (1.00) | 0.430 (1.00) | 0.410 (0.95) | -- |
| 5 | 0.436 | 0.000 | 0.976 | 95 (42/53) | 0.440 (1.00) | 0.440 (1.00) | 0.420 (0.95) | 0.450 (1.00) |

dynamics: `{"proposal_coverage": 0.53, "headroom": {"n": 17, "wrong": 13, "abstained": 4, "recovered": 6}, "repair": 8, "repair_from_all_wrong": 2, "damage": 0, "peer_influence": {"n": 126, "switched": 97, "n_majority_right": 42, "switched_majority_right": 37, "n_majority_wrong": 84, "switched_majority_wrong": 60}, "label_changes": 207}`

## Bootstrap (paired, 95%)

`{"aggregator": "plurality", "unit": "item", "n_units": 100, "replicates": 1000, "debate: round 5 - round 0": {"diff": 0.08000000000000002, "ci95": [0.02999999999999997, 0.13999999999999996]}}`

## Cost per phase

`{"initial": {"calls": 500, "gen_tokens": 689812, "think_tokens": 642934, "failed": 0, "retried": 3}, "orch:initial": {"calls": 100, "gen_tokens": 107032, "think_tokens": 97765, "failed": 0, "retried": 0}, "rev:debate": {"calls": 2500, "gen_tokens": 2086666, "think_tokens": 1843675, "failed": 0, "retried": 0}, "orch:debate": {"calls": 100, "gen_tokens": 60829, "think_tokens": 51274, "failed": 0, "retried": 0}}`
