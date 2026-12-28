# Panel run: 100 items, 4 agents, 5 revision round(s)
gold: {'G': 15, 'H': 11, 'J': 13, 'B': 10, 'F': 11, 'C': 7, 'D': 7, 'A': 13, 'E': 9, 'I': 4}; primary aggregator: vote_then_judge

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | vote_then_judge acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|
| 0 | 0.388 | 0.000 | 0.703 | 54 (26/28) | 0.340 (0.86) | 0.340 (0.86) | 0.260 (0.54) |
| 1 | 0.438 | 0.000 | 0.850 | 74 (34/40) | 0.430 (0.94) | 0.430 (0.94) | 0.340 (0.74) |
| 2 | 0.465 | 0.000 | 0.943 | 90 (44/46) | 0.450 (0.98) | 0.450 (0.98) | 0.440 (0.90) |
| 3 | 0.463 | 0.000 | 0.970 | 95 (44/51) | 0.450 (0.97) | 0.450 (0.97) | 0.440 (0.95) |
| 4 | 0.463 | 0.000 | 0.967 | 94 (44/50) | 0.450 (0.98) | 0.450 (0.98) | 0.440 (0.94) |
| 5 | 0.472 | 0.000 | 0.975 | 96 (45/51) | 0.460 (0.97) | 0.490 (1.00) | 0.450 (0.96) |

dynamics: `{"proposal_coverage": 0.55, "headroom": {"n": 21, "wrong": 12, "abstained": 9, "recovered": 14}, "repair": 16, "repair_from_all_wrong": 2, "damage": 1, "peer_influence": {"n": 181, "switched": 107, "n_majority_right": 64, "switched_majority_right": 44, "n_majority_wrong": 117, "switched_majority_wrong": 63}, "label_changes": 165}`

## Bootstrap (paired, 95%)

`{"aggregator": "vote_then_judge", "unit": "item", "n_units": 100, "replicates": 1000, "debate: round 5 - round 0": {"diff": 0.14999999999999997, "ci95": [0.08000000000000002, 0.23000000000000004]}}`

## Cost per phase

`{"initial": {"calls": 400, "gen_tokens": 738736, "think_tokens": 689565, "failed": 0, "retried": 1}, "rev:debate": {"calls": 2000, "gen_tokens": 1477071, "think_tokens": 1293147, "failed": 0, "retried": 1}, "orch:debate": {"calls": 100, "gen_tokens": 78305, "think_tokens": 68599, "failed": 0, "retried": 0}}`
