# Panel run: 100 items, 5 agents, 10 revision round(s)
gold: {'G': 15, 'H': 11, 'J': 13, 'B': 10, 'F': 11, 'C': 7, 'D': 7, 'A': 13, 'E': 9, 'I': 4}; primary aggregator: plurality

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | strict_majority acc (cov) | unanimous acc (cov) | orchestrator acc (cov) |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.408 | 0.006 | 0.743 | 55 (26/29) | 0.440 (0.93) | 0.420 (0.91) | 0.270 (0.56) | 0.450 (0.99) |
| 1 | 0.456 | 0.004 | 0.913 | 82 (41/41) | 0.460 (0.99) | 0.460 (0.99) | 0.420 (0.83) | -- |
| 2 | 0.456 | 0.000 | 0.954 | 91 (44/47) | 0.460 (1.00) | 0.460 (1.00) | 0.440 (0.91) | -- |
| 3 | 0.460 | 0.000 | 0.972 | 94 (45/49) | 0.460 (1.00) | 0.460 (1.00) | 0.450 (0.94) | -- |
| 4 | 0.460 | 0.000 | 0.996 | 99 (46/53) | 0.460 (1.00) | 0.460 (1.00) | 0.460 (0.99) | -- |
| 5 | 0.460 | 0.000 | 0.996 | 99 (46/53) | 0.460 (1.00) | 0.460 (1.00) | 0.460 (0.99) | -- |
| 6 | 0.460 | 0.000 | 1.000 | 100 (46/54) | 0.460 (1.00) | 0.460 (1.00) | 0.460 (1.00) | -- |
| 7 | 0.460 | 0.000 | 1.000 | 100 (46/54) | 0.460 (1.00) | 0.460 (1.00) | 0.460 (1.00) | -- |
| 8 | 0.458 | 0.000 | 0.996 | 99 (45/54) | 0.460 (1.00) | 0.460 (1.00) | 0.450 (0.99) | -- |
| 9 | 0.458 | 0.000 | 0.992 | 98 (45/53) | 0.460 (1.00) | 0.460 (1.00) | 0.450 (0.98) | -- |
| 10 | 0.458 | 0.000 | 0.990 | 98 (45/53) | 0.460 (1.00) | 0.460 (1.00) | 0.450 (0.98) | 0.450 (1.00) |

dynamics: `{"proposal_coverage": 0.54, "headroom": {"n": 10, "wrong": 8, "abstained": 2, "recovered": 3}, "repair": 3, "repair_from_all_wrong": 0, "damage": 1, "peer_influence": {"n": 105, "switched": 73, "n_majority_right": 32, "switched_majority_right": 29, "n_majority_wrong": 73, "switched_majority_wrong": 44}, "label_changes": 155}`

## Bootstrap (paired, 95%)

`{"aggregator": "plurality", "unit": "item", "n_units": 100, "replicates": 1000, "debate: round 10 - round 0": {"diff": 0.020000000000000018, "ci95": [-0.019999999999999962, 0.06]}}`

## Cost per phase

`{"initial": {"calls": 500, "gen_tokens": 827750, "think_tokens": 780932, "failed": 3, "retried": 8}, "orch:initial": {"calls": 100, "gen_tokens": 114271, "think_tokens": 104359, "failed": 1, "retried": 2}, "rev:debate": {"calls": 5000, "gen_tokens": 2448745, "think_tokens": 1904329, "failed": 2, "retried": 15}, "orch:debate": {"calls": 100, "gen_tokens": 41182, "think_tokens": 30627, "failed": 0, "retried": 1}}`
