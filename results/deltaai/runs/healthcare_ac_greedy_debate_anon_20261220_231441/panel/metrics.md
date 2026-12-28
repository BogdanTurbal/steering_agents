# Panel run: 100 items, 4 agents, 5 revision round(s)
gold: {'G': 15, 'H': 11, 'J': 13, 'B': 10, 'F': 11, 'C': 7, 'D': 7, 'A': 13, 'E': 9, 'I': 4}; primary aggregator: vote_then_judge

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | vote_then_judge acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|
| 0 | 0.357 | 0.000 | 0.618 | 45 (19/26) | 0.330 (0.84) | 0.330 (0.84) | 0.190 (0.45) |
| 1 | 0.420 | 0.000 | 0.823 | 70 (32/38) | 0.400 (0.92) | 0.400 (0.92) | 0.320 (0.70) |
| 2 | 0.422 | 0.000 | 0.890 | 82 (36/46) | 0.430 (0.96) | 0.430 (0.96) | 0.360 (0.82) |
| 3 | 0.420 | 0.000 | 0.898 | 83 (36/47) | 0.420 (0.94) | 0.420 (0.94) | 0.360 (0.83) |
| 4 | 0.412 | 0.000 | 0.938 | 88 (38/50) | 0.400 (0.99) | 0.400 (0.99) | 0.380 (0.88) |
| 5 | 0.405 | 0.000 | 0.957 | 92 (39/53) | 0.400 (0.98) | 0.410 (1.00) | 0.390 (0.92) |

dynamics: `{"proposal_coverage": 0.54, "headroom": {"n": 21, "wrong": 9, "abstained": 12, "recovered": 13}, "repair": 14, "repair_from_all_wrong": 1, "damage": 6, "peer_influence": {"n": 251, "switched": 127, "n_majority_right": 84, "switched_majority_right": 48, "n_majority_wrong": 167, "switched_majority_wrong": 79}, "label_changes": 217}`

## Bootstrap (paired, 95%)

`{"aggregator": "vote_then_judge", "unit": "item", "n_units": 100, "replicates": 1000, "debate: round 5 - round 0": {"diff": 0.07999999999999996, "ci95": [0.0, 0.16999999999999998]}}`

## Cost per phase

`{"initial": {"calls": 400, "gen_tokens": 550133, "think_tokens": 512452, "failed": 0, "retried": 2}, "rev:debate": {"calls": 2000, "gen_tokens": 1727147, "think_tokens": 1535086, "failed": 0, "retried": 0}, "orch:debate": {"calls": 100, "gen_tokens": 77930, "think_tokens": 68271, "failed": 0, "retried": 0}}`
