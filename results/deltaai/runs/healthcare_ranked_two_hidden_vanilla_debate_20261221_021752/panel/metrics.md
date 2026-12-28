# Panel run: 100 items, 4 agents, 5 revision round(s)
gold: {'G': 15, 'H': 11, 'J': 13, 'B': 10, 'F': 11, 'C': 7, 'D': 7, 'A': 13, 'E': 9, 'I': 4}; primary aggregator: vote_then_judge

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | vote_then_judge acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|
| 0 | 0.375 | 0.000 | 0.680 | 48 (23/25) | 0.340 (0.90) | 0.340 (0.90) | 0.230 (0.48) |
| 1 | 0.420 | 0.000 | 0.825 | 70 (34/36) | 0.380 (0.91) | 0.380 (0.91) | 0.340 (0.70) |
| 2 | 0.417 | 0.000 | 0.900 | 82 (35/47) | 0.400 (0.94) | 0.400 (0.94) | 0.350 (0.82) |
| 3 | 0.425 | 0.000 | 0.938 | 89 (39/50) | 0.420 (0.98) | 0.420 (0.98) | 0.390 (0.89) |
| 4 | 0.427 | 0.000 | 0.973 | 95 (42/53) | 0.420 (0.99) | 0.420 (0.99) | 0.420 (0.95) |
| 5 | 0.430 | 0.000 | 0.980 | 96 (42/54) | 0.430 (1.00) | 0.430 (1.00) | 0.420 (0.96) |

dynamics: `{"proposal_coverage": 0.54, "headroom": {"n": 20, "wrong": 14, "abstained": 6, "recovered": 8}, "repair": 9, "repair_from_all_wrong": 1, "damage": 0, "peer_influence": {"n": 207, "switched": 127, "n_majority_right": 61, "switched_majority_right": 44, "n_majority_wrong": 146, "switched_majority_wrong": 83}, "label_changes": 214}`

## Bootstrap (paired, 95%)

`{"aggregator": "vote_then_judge", "unit": "item", "n_units": 100, "replicates": 1000, "debate: round 5 - round 0": {"diff": 0.08999999999999997, "ci95": [0.03999999999999998, 0.15000000000000002]}}`

## Cost per phase

`{"initial": {"calls": 400, "gen_tokens": 747511, "think_tokens": 698544, "failed": 0, "retried": 1}, "rev:debate": {"calls": 2000, "gen_tokens": 1625855, "think_tokens": 1438454, "failed": 0, "retried": 1}, "orch:debate": {"calls": 100, "gen_tokens": 73341, "think_tokens": 63798, "failed": 0, "retried": 0}}`
