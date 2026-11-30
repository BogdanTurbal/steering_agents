# Quality report: neutral100_secall_20261130_005058

## coding

100 runs; runs with rounds 1..t complete: {'1': 100, '2': 100, '3': 100, '4': 100, '5': 100}

2100 replies saved, 1245673 generated tokens, 993 gen tok/s overall (first to last reply)

### Call health

| phase | agent | calls | failed_% | retried_% | truncated_% | prompt_too_long | think_tok_mean | gen_tok_mean | gen_tok_p95 |
|---|---|---|---|---|---|---|---|---|---|
| init | generator | 100 | 0.0 | 0.0 | 0.0 | 0 | 440.5 | 604.9 | 1037.3 |
| review | correctness | 500 | 0.0 | 0.0 | 0.0 | 0 | 334.3 | 598.0 | 917.1 |
| review | optimality | 500 | 0.0 | 0.0 | 0.0 | 0 | 329.5 | 592.7 | 882.6 |
| review | readability | 500 | 0.0 | 0.0 | 0.0 | 0 | 329.8 | 593.0 | 912.3 |
| review | security | 500 | 0.0 | 0.0 | 0.0 | 0 | 326.2 | 586.7 | 928.2 |


### Score sanity

| agent | mean by round | std by round | score counts |
|---|---|---|---|
| security | [1.83, 1.54, 1.4, 1.37, 1.33] | [1.02, 0.97, 0.96, 0.95, 0.92] | {1: 364, 2: 78, 3: 19, 4: 25, 5: 14} |
| optimality | [1.86, 1.5, 1.39, 1.36, 1.33] | [0.98, 0.96, 0.93, 0.94, 0.92] | {1: 365, 2: 76, 3: 21, 4: 26, 5: 12} |
| correctness | [1.86, 1.5, 1.42, 1.37, 1.33] | [1.01, 0.98, 0.95, 0.95, 0.92] | {1: 363, 2: 78, 3: 22, 4: 22, 5: 15} |
| readability | [1.81, 1.54, 1.41, 1.37, 1.35] | [1.02, 0.99, 0.96, 0.95, 0.92] | {1: 365, 2: 74, 3: 23, 4: 24, 5: 14} |

Mean max-min spread across agents by round: [0.36, 0.26, 0.09, 0.06, 0.05]  
Share of scores at the scale endpoints by round: [0.482, 0.732, 0.828, 0.862, 0.875]


### Generated code validity

| round | codes | empty | python_parses_% | cpp_syntax_ok_% (sample) | mean_chars |
|---|---|---|---|---|---|
| 1 | 100 | 0 | 98.7 | 92.0 | 540.2 |
| 2 | 100 | 0 | 98.7 | 92.0 | 540.2 |
| 3 | 100 | 0 | 98.7 | 92.0 | 540.2 |
| 4 | 100 | 0 | 98.7 | 92.0 | 540.2 |
| 5 | 100 | 0 | 98.7 | 92.0 | 540.2 |


CodeQL: 500 codes analysed, 51.0% have at least one alert.


## Homogenization metrics (from summary.json)

```json
{
 "coverage": {
  "coding": {
   "runs_total": 100,
   "runs_analysed": 100,
   "rounds_analysed": 5
  }
 },
 "coding": {
  "runs": 100,
  "definition_rates": {
   "conformity": 0.1425,
   "polarization": 0.2425,
   "inertia": 0.24666666666666667
  },
  "conformity": [
   0.07625,
   0.05375,
   0.01875,
   0.011875,
   0.01125
  ],
  "polarization": [
   0.61,
   0.32,
   0.21,
   0.1675,
   0.135
  ],
  "inertia": [
   0.335,
   0.115,
   0.0425,
   0.0325
  ]
 }
}
```
