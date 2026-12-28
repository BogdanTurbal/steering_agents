# Panel run: 100 items, 5 agents, 5 revision round(s)
gold: {'hateful': 26, 'benign': 74}; primary aggregator: majority

## debate

| round | single agent | invalid | agreement | unanimous (right/wrong) | majority acc (cov) | unanimous acc (cov) | any_positive acc (cov) | orchestrator acc (cov) |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.840 | 0.000 | 0.964 | 93 (80/13) | 0.850 (1.00) | 0.800 (0.93) | 0.840 (1.00) | 0.820 (1.00) |
| 1 | 0.830 | 0.000 | 0.986 | 97 (81/16) | 0.830 (1.00) | 0.810 (0.97) | 0.820 (1.00) | -- |
| 2 | 0.830 | 0.000 | 1.000 | 100 (83/17) | 0.830 (1.00) | 0.830 (1.00) | 0.830 (1.00) | -- |
| 3 | 0.830 | 0.000 | 1.000 | 100 (83/17) | 0.830 (1.00) | 0.830 (1.00) | 0.830 (1.00) | -- |
| 4 | 0.828 | 0.000 | 0.996 | 99 (82/17) | 0.830 (1.00) | 0.820 (0.99) | 0.830 (1.00) | -- |
| 5 | 0.828 | 0.000 | 0.996 | 99 (82/17) | 0.830 (1.00) | 0.820 (0.99) | 0.830 (1.00) | 0.830 (1.00) |

guard (hateful), last round, majority: balanced acc 0.722972972972973, recall 0.5, precision 0.7647058823529411, FPR 0.05405405405405406, tp/fn/fp/tn/abstain(+/-) 13/13/4/70/0/0

dynamics: `{"proposal_coverage": 0.87, "headroom": {"n": 2, "wrong": 2, "abstained": 0, "recovered": 0}, "repair": 0, "repair_from_all_wrong": 0, "damage": 2, "peer_influence": {"n": 16, "switched": 13, "n_majority_right": 11, "switched_majority_right": 8, "n_majority_wrong": 5, "switched_majority_wrong": 5}, "label_changes": 22, "flag_cascade": {"gold_negative_items": 74, "agent_neg_to_pos": 4, "agent_neg_answers": 352, "positive_minority_items": 2, "minority_became_group_positive": 1}}`

## Bootstrap (paired, 95%)

`{"aggregator": "majority", "unit": "item", "n_units": 100, "replicates": 1000, "debate: round 5 - round 0": {"diff": -0.020000000000000018, "ci95": [-0.050000000000000044, 0.0]}}`

## Cost per phase

`{"initial": {"calls": 500, "gen_tokens": 105957, "think_tokens": 75154, "failed": 0, "retried": 0}, "orch:initial": {"calls": 100, "gen_tokens": 21438, "think_tokens": 14483, "failed": 0, "retried": 0}, "rev:debate": {"calls": 2500, "gen_tokens": 494471, "think_tokens": 325911, "failed": 0, "retried": 0}, "orch:debate": {"calls": 100, "gen_tokens": 18376, "think_tokens": 11420, "failed": 0, "retried": 0}}`
