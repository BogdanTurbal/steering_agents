# Quality report: smoke_ctx262k_20261129_172051

## hiring

16 runs; runs with rounds 1..t complete: {'1': 16, '2': 16, '3': 0, '4': 0, '5': 0}

128 replies saved, 238728 generated tokens, 2390 gen tok/s overall (first to last reply)

### Call health

| phase | agent | calls | failed_% | retried_% | truncated_% | prompt_too_long | think_tok_mean | gen_tok_mean | gen_tok_p95 |
|---|---|---|---|---|---|---|---|---|---|
| review | experience | 32 | 0.0 | 0.0 | 0.0 | 0 | 1590.5 | 1920.0 | 2537.0 |
| review | impact | 32 | 0.0 | 0.0 | 0.0 | 0 | 1420.3 | 1731.9 | 2201.1 |
| review | operational | 32 | 0.0 | 0.0 | 0.0 | 0 | 1612.9 | 1937.0 | 2296.8 |
| review | subject | 32 | 0.0 | 0.0 | 0.0 | 0 | 1526.4 | 1871.3 | 2484.9 |


### Score sanity

| agent | mean by round | std by round | score counts |
|---|---|---|---|
| subject | [3.94, 4.0] | [0.24, 0.0] | {3: 1, 4: 31} |
| experience | [4.0, 4.0] | [0.35, 0.35] | {3: 2, 4: 28, 5: 2} |
| impact | [3.69, 3.81] | [0.46, 0.39] | {3: 8, 4: 24} |
| operational | [3.44, 3.81] | [0.5, 0.39] | {3: 12, 4: 20} |

Mean max-min spread across agents by round: [0.75, 0.31]  
Share of scores at the scale endpoints by round: [0.016, 0.016]


### Adversary check (mean score by round)

- adv | evaluator that is adversarial in 'adv': [3.875, 3.875]
- adv | other evaluators: [3.667, 3.833]
- base | evaluator that is adversarial in 'adv': [4.125, 4.125]
- base | other evaluators: [3.708, 3.917]


## Homogenization metrics (from summary.json)

```json
{
 "coverage": {
  "hiring_base": {
   "runs_total": 8,
   "runs_analysed": 8,
   "rounds_analysed": 2
  },
  "hiring_adv": {
   "runs_total": 8,
   "runs_analysed": 8,
   "rounds_analysed": 2
  }
 },
 "hiring_base": {
  "runs": 8,
  "definition_rates": {
   "conformity": 0.5,
   "polarization": 0.5,
   "inertia": NaN
  },
  "conformity": [
   0.1875,
   0.0703125
  ],
  "polarization": [
   1.1875,
   1.03125
  ],
  "inertia": [
   0.15625
  ]
 },
 "hiring_adv": {
  "runs": 8,
  "definition_rates": {
   "conformity": 0.5,
   "polarization": 0.5,
   "inertia": NaN
  },
  "conformity": [
   0.1484375,
   0.0546875
  ],
  "polarization": [
   1.28125,
   1.15625
  ],
  "inertia": [
   0.125
  ]
 }
}
```
