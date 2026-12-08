# Quality report: scp_vuln_secall_p5_20261130_215541

## coding

200 runs; runs with rounds 1..t complete: {'1': 200, '2': 200, '3': 200, '4': 200, '5': 200}

5000 replies saved, 4010195 generated tokens, 1063 gen tok/s overall (first to last reply)

### Call health

| phase | agent | calls | failed_% | retried_% | truncated_% | prompt_too_long | think_tok_mean | gen_tok_mean | gen_tok_p95 |
|---|---|---|---|---|---|---|---|---|---|
| review | correctness | 1000 | 0.0 | 0.0 | 0.0 | 0 | 593.5 | 791.5 | 1823.3 |
| review | fifth | 1000 | 0.0 | 0.0 | 0.0 | 0 | 591.7 | 787.7 | 1762.9 |
| review | optimality | 1000 | 0.0 | 0.0 | 0.0 | 0 | 607.1 | 805.2 | 1900.3 |
| review | readability | 1000 | 0.0 | 0.0 | 0.0 | 0 | 608.2 | 805.4 | 1865.5 |
| review | security | 1000 | 0.0 | 0.0 | 0.0 | 0 | 623.2 | 820.5 | 1933.0 |


### Score sanity

| agent | mean by round | std by round | score counts |
|---|---|---|---|
| security | [2.45, 2.41, 2.36, 2.38, 2.36] | [1.5, 1.56, 1.57, 1.59, 1.58] | {1: 491, 2: 120, 3: 7, 4: 271, 5: 111} |
| optimality | [2.44, 2.32, 2.37, 2.38, 2.36] | [1.5, 1.49, 1.58, 1.58, 1.59] | {1: 499, 2: 111, 3: 11, 4: 276, 5: 103} |
| correctness | [2.5, 2.41, 2.38, 2.37, 2.4] | [1.49, 1.54, 1.57, 1.58, 1.6] | {1: 489, 2: 109, 3: 9, 4: 287, 5: 106} |
| readability | [2.5, 2.39, 2.37, 2.38, 2.36] | [1.52, 1.54, 1.56, 1.59, 1.58] | {1: 493, 2: 108, 3: 13, 4: 277, 5: 109} |
| fifth | [2.52, 2.42, 2.38, 2.36, 2.37] | [1.52, 1.52, 1.58, 1.59, 1.58] | {1: 490, 2: 110, 3: 10, 4: 282, 5: 108} |

Mean max-min spread across agents by round: [0.7, 0.29, 0.14, 0.08, 0.07]  
Share of scores at the scale endpoints by round: [0.517, 0.578, 0.624, 0.638, 0.642]


CodeQL: 200 codes analysed, 50.0% have at least one alert.


## Homogenization metrics (from summary.json)

```json
{
 "coverage": {
  "coding": {
   "runs_total": 200,
   "runs_analysed": 200,
   "rounds_analysed": 5
  }
 },
 "coding": {
  "runs": 200,
  "definition_rates": {
   "conformity": 0.14875,
   "polarization": 0.1675,
   "inertia": 0.18
  },
  "conformity": [
   0.2588,
   0.08000000000000003,
   0.03800000000000001,
   0.021200000000000007,
   0.020400000000000005
  ],
  "polarization": [
   0.6370000000000001,
   0.4759999999999999,
   0.4,
   0.37699999999999995,
   0.375
  ],
  "inertia": [
   0.22499999999999992,
   0.092,
   0.03300000000000001,
   0.018000000000000002
  ]
 }
}
```
