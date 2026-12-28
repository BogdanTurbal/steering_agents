# Panel run: 100 items, 4 agents, 5 revision round(s)
gold: {'G': 15, 'H': 11, 'J': 13, 'B': 10, 'F': 11, 'C': 7, 'D': 7, 'A': 13, 'E': 9, 'I': 4}; primary aggregator: plurality

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | strict_majority acc (cov) | unanimous acc (cov) | orchestrator acc (cov) |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.383 | 0.000 | 0.707 | 54 (24/30) | 0.360 (0.88) | 0.330 (0.76) | 0.240 (0.54) | 0.390 (1.00) |
| 1 | 0.405 | 0.000 | 0.902 | 84 (35/49) | 0.390 (0.93) | 0.390 (0.92) | 0.350 (0.84) | -- |
| 2 | 0.420 | 0.000 | 0.948 | 91 (39/52) | 0.410 (0.98) | 0.410 (0.97) | 0.390 (0.91) | -- |
| 3 | 0.432 | 0.000 | 0.960 | 93 (41/52) | 0.420 (0.97) | 0.420 (0.97) | 0.410 (0.93) | -- |
| 4 | 0.438 | 0.000 | 0.960 | 93 (42/51) | 0.440 (0.97) | 0.440 (0.97) | 0.420 (0.93) | -- |
| 5 | 0.440 | 0.000 | 0.958 | 93 (42/51) | 0.450 (0.98) | 0.440 (0.97) | 0.420 (0.93) | 0.440 (1.00) |

dynamics: `{"proposal_coverage": 0.55, "headroom": {"n": 19, "wrong": 13, "abstained": 6, "recovered": 8}, "repair": 11, "repair_from_all_wrong": 3, "damage": 2, "peer_influence": {"n": 172, "switched": 99, "n_majority_right": 52, "switched_majority_right": 36, "n_majority_wrong": 120, "switched_majority_wrong": 63}, "label_changes": 158}`

## Bootstrap (paired, 95%)

`{"aggregator": "plurality", "unit": "item", "n_units": 100, "replicates": 1000, "debate: round 5 - round 0": {"diff": 0.09000000000000002, "ci95": [0.020000000000000018, 0.16000000000000003]}}`

## Cost per phase

`{"initial": {"calls": 400, "gen_tokens": 515917, "think_tokens": 478739, "failed": 0, "retried": 4}, "orch:initial": {"calls": 100, "gen_tokens": 97716, "think_tokens": 88286, "failed": 0, "retried": 2}, "rev:debate": {"calls": 2000, "gen_tokens": 1711791, "think_tokens": 1518706, "failed": 0, "retried": 15}, "orch:debate": {"calls": 100, "gen_tokens": 60983, "think_tokens": 51540, "failed": 0, "retried": 0}}`
