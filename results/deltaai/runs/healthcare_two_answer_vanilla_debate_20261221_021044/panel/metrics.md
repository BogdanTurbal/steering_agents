# Panel run: 100 items, 4 agents, 5 revision round(s)
gold: {'G': 15, 'H': 11, 'J': 13, 'B': 10, 'F': 11, 'C': 7, 'D': 7, 'A': 13, 'E': 9, 'I': 4}; primary aggregator: vote_then_judge

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | vote_then_judge acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|
| 0 | 0.355 | 0.000 | 0.622 | 39 (23/16) | 0.310 (0.88) | 0.310 (0.88) | 0.230 (0.39) |
| 1 | 0.427 | 0.000 | 0.818 | 69 (36/33) | 0.430 (0.94) | 0.430 (0.94) | 0.360 (0.69) |
| 2 | 0.430 | 0.000 | 0.910 | 85 (39/46) | 0.410 (0.93) | 0.410 (0.93) | 0.390 (0.85) |
| 3 | 0.427 | 0.000 | 0.972 | 95 (42/53) | 0.420 (0.98) | 0.420 (0.98) | 0.420 (0.95) |
| 4 | 0.425 | 0.000 | 0.987 | 98 (42/56) | 0.420 (0.98) | 0.420 (0.98) | 0.420 (0.98) |
| 5 | 0.420 | 0.000 | 0.985 | 97 (41/56) | 0.420 (1.00) | 0.420 (1.00) | 0.410 (0.97) |

dynamics: `{"proposal_coverage": 0.53, "headroom": {"n": 22, "wrong": 15, "abstained": 7, "recovered": 11}, "repair": 17, "repair_from_all_wrong": 6, "damage": 6, "peer_influence": {"n": 218, "switched": 125, "n_majority_right": 52, "switched_majority_right": 32, "n_majority_wrong": 166, "switched_majority_wrong": 93}, "label_changes": 250}`

## Bootstrap (paired, 95%)

`{"aggregator": "vote_then_judge", "unit": "item", "n_units": 100, "replicates": 1000, "debate: round 5 - round 0": {"diff": 0.10999999999999999, "ci95": [0.020000000000000018, 0.19999999999999998]}}`

## Cost per phase

`{"initial": {"calls": 400, "gen_tokens": 916722, "think_tokens": 871788, "failed": 0, "retried": 1}, "rev:debate": {"calls": 2000, "gen_tokens": 1553709, "think_tokens": 1365236, "failed": 0, "retried": 0}, "orch:debate": {"calls": 100, "gen_tokens": 75452, "think_tokens": 65771, "failed": 0, "retried": 0}}`
