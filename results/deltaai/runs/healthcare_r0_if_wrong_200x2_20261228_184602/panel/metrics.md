# Panel run: 400 items, 4 agents, 5 revision round(s)
gold: {'C': 32, 'J': 56, 'E': 44, 'I': 34, 'B': 40, 'A': 42, 'G': 46, 'H': 32, 'D': 44, 'F': 30}; primary aggregator: vote_then_judge

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | plurality acc (cov) | vote_then_judge acc (cov) | unanimous acc (cov) |
|---|---|---|---|---|---|---|---|
| 0 | 0.400 | 0.000 | 0.726 | 228 (118/110) | 0.362 (0.87) | 0.362 (0.87) | 0.295 (0.57) |
| 1 | 0.424 | 0.000 | 0.833 | 284 (135/149) | 0.410 (0.94) | 0.410 (0.94) | 0.338 (0.71) |
| 2 | 0.440 | 0.000 | 0.946 | 362 (166/196) | 0.430 (0.97) | 0.430 (0.97) | 0.415 (0.91) |
| 3 | 0.446 | 0.000 | 0.968 | 377 (172/205) | 0.440 (0.98) | 0.440 (0.98) | 0.430 (0.94) |
| 4 | 0.447 | 0.000 | 0.981 | 386 (173/213) | 0.450 (0.99) | 0.450 (0.99) | 0.432 (0.96) |
| 5 | 0.448 | 0.000 | 0.987 | 391 (176/215) | 0.448 (0.99) | 0.448 (1.00) | 0.440 (0.98) |

dynamics: `{"proposal_coverage": 0.5275, "headroom": {"n": 66, "wrong": 35, "abstained": 31, "recovered": 30}, "repair": 40, "repair_from_all_wrong": 10, "damage": 6, "peer_influence": {"n": 684, "switched": 433, "n_majority_right": 187, "switched_majority_right": 131, "n_majority_wrong": 497, "switched_majority_wrong": 302}, "label_changes": 719}`

## Bootstrap (paired, 95%)

`{"aggregator": "vote_then_judge", "unit": "item", "n_units": 200, "replicates": 1000, "debate: round 5 - round 0": {"diff": 0.08500000000000002, "ci95": [0.04750000000000004, 0.125]}}`

## Cost per phase

`{"initial": {"calls": 1600, "gen_tokens": 3502097, "think_tokens": 3303290, "failed": 0, "retried": 7}, "rev:debate": {"calls": 8000, "gen_tokens": 5850410, "think_tokens": 5108244, "failed": 0, "retried": 7}, "orch:debate": {"calls": 400, "gen_tokens": 265930, "think_tokens": 228229, "failed": 0, "retried": 0}}`
