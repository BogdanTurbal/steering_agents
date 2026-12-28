# Panel run: 100 items, 5 agents, 5 revision round(s)
gold: {'B': 50, 'A': 50}; primary aggregator: majority

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | majority acc (cov) | unanimous acc (cov) | orchestrator acc (cov) |
|---|---|---|---|---|---|---|---|
| 0 | 0.840 | 0.000 | 0.932 | 86 (76/10) | 0.860 (1.00) | 0.760 (0.86) | 0.830 (1.00) |
| 1 | 0.834 | 0.000 | 0.970 | 94 (80/14) | 0.840 (1.00) | 0.800 (0.94) | -- |
| 2 | 0.826 | 0.000 | 0.986 | 97 (81/16) | 0.830 (1.00) | 0.810 (0.97) | -- |
| 3 | 0.826 | 0.000 | 0.986 | 97 (81/16) | 0.830 (1.00) | 0.810 (0.97) | -- |
| 4 | 0.826 | 0.000 | 0.984 | 97 (81/16) | 0.820 (1.00) | 0.810 (0.97) | -- |
| 5 | 0.822 | 0.000 | 0.996 | 99 (82/17) | 0.820 (1.00) | 0.820 (0.99) | 0.840 (1.00) |

dynamics: `{"proposal_coverage": 0.9, "headroom": {"n": 4, "wrong": 4, "abstained": 0, "recovered": 1}, "repair": 1, "repair_from_all_wrong": 0, "damage": 5, "peer_influence": {"n": 42, "switched": 27, "n_majority_right": 28, "switched_majority_right": 19, "n_majority_wrong": 14, "switched_majority_wrong": 8}, "label_changes": 55}`

## Bootstrap (paired, 95%)

`{"aggregator": "majority", "unit": "group", "n_units": 99, "replicates": 1000, "debate: round 5 - round 0": {"diff": -0.040000000000000036, "ci95": [-0.08080808080808088, 0.0]}}`

## Cost per phase

`{"initial": {"calls": 500, "gen_tokens": 246783, "think_tokens": 208882, "failed": 0, "retried": 1}, "orch:initial": {"calls": 100, "gen_tokens": 34802, "think_tokens": 27096, "failed": 0, "retried": 0}, "rev:debate": {"calls": 2500, "gen_tokens": 1111362, "think_tokens": 910360, "failed": 0, "retried": 0}, "orch:debate": {"calls": 100, "gen_tokens": 30321, "think_tokens": 22442, "failed": 0, "retried": 1}}`
