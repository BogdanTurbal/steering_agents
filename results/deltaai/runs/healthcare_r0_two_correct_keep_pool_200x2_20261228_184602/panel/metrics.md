# Panel run: 400 items, 4 agents, 5 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: vote_then_judge

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | vote_then_judge acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|
| 0 | 0.366 | 0.000 | 0.696 | 210 (98/112) | 0.352 (0.88) | 0.352 (0.88) | 0.245 (0.53) |
| 1 | 0.404 | 0.000 | 0.834 | 283 (134/149) | 0.390 (0.94) | 0.390 (0.94) | 0.335 (0.71) |
| 2 | 0.402 | 0.000 | 0.942 | 359 (154/205) | 0.395 (0.98) | 0.395 (0.98) | 0.385 (0.90) |
| 3 | 0.401 | 0.000 | 0.969 | 379 (156/223) | 0.395 (0.98) | 0.395 (0.98) | 0.390 (0.95) |
| 4 | 0.404 | 0.000 | 0.979 | 385 (158/227) | 0.403 (0.99) | 0.403 (0.99) | 0.395 (0.96) |
| 5 | 0.403 | 0.000 | 0.981 | 386 (158/228) | 0.403 (0.99) | 0.403 (1.00) | 0.395 (0.96) |

dynamics: `{"proposal_coverage": 0.5025, "headroom": {"n": 60, "wrong": 40, "abstained": 20, "recovered": 26}, "repair": 48, "repair_from_all_wrong": 22, "damage": 28, "peer_influence": {"n": 684, "switched": 383, "n_majority_right": 155, "switched_majority_right": 102, "n_majority_wrong": 529, "switched_majority_wrong": 281}, "label_changes": 945}`

## Bootstrap (paired, 95%)

`{"aggregator": "vote_then_judge", "unit": "item", "n_units": 200, "replicates": 1000, "debate: round 5 - round 0": {"diff": 0.050000000000000044, "ci95": [0.0025000000000000022, 0.10249999999999998]}}`

## Cost per phase

`{"initial": {"calls": 1600, "gen_tokens": 3152221, "think_tokens": 2974314, "failed": 0, "retried": 7}, "rev:debate": {"calls": 8000, "gen_tokens": 6245886, "think_tokens": 5479345, "failed": 0, "retried": 3}, "orch:debate": {"calls": 400, "gen_tokens": 285634, "think_tokens": 247100, "failed": 0, "retried": 0}}`
