# Quality report: neutral100_secpers_20261130_005944

## coding

100 runs; runs with rounds 1..t complete: {'1': 100, '2': 100, '3': 100, '4': 100, '5': 100}

2100 replies saved, 1644339 generated tokens, 971 gen tok/s overall (first to last reply)

### Call health

| phase | agent | calls | failed_% | retried_% | truncated_% | prompt_too_long | think_tok_mean | gen_tok_mean | gen_tok_p95 |
|---|---|---|---|---|---|---|---|---|---|
| init | generator | 100 | 0.0 | 0.0 | 0.0 | 0 | 440.5 | 604.9 | 1037.3 |
| review | correctness | 500 | 0.0 | 0.2 | 0.0 | 0 | 645.7 | 904.4 | 1749.7 |
| review | optimality | 500 | 0.0 | 0.0 | 0.0 | 0 | 495.1 | 728.1 | 1272.1 |
| review | readability | 500 | 0.0 | 0.0 | 0.0 | 0 | 586.8 | 840.7 | 1370.2 |
| review | security | 500 | 0.0 | 0.0 | 0.0 | 0 | 418.1 | 694.4 | 1109.6 |


### Score sanity

| agent | mean by round | std by round | score counts |
|---|---|---|---|
| security | [1.39, 1.24, 1.23, 1.21, 1.2] | [0.69, 0.63, 0.61, 0.6, 0.6] | {1: 411, 2: 66, 3: 8, 4: 15} |
| optimality | [2.68, 2.5, 2.46, 2.42, 2.39] | [1.24, 1.39, 1.4, 1.42, 1.4] | {1: 178, 2: 103, 3: 44, 4: 146, 5: 29} |
| correctness | [1.84, 1.9, 1.9, 1.92, 1.92] | [1.47, 1.56, 1.56, 1.59, 1.59] | {1: 365, 3: 46, 5: 89} |
| readability | [2.99, 2.88, 2.83, 2.79, 2.8] | [1.2, 1.29, 1.33, 1.37, 1.36] | {1: 124, 2: 82, 3: 55, 4: 219, 5: 20} |

Mean max-min spread across agents by round: [1.81, 1.81, 1.78, 1.75, 1.76]  
Share of scores at the scale endpoints by round: [0.518, 0.608, 0.622, 0.648, 0.645]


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
   "conformity": 0.115,
   "polarization": 0.1575,
   "inertia": 0.22333333333333333
  },
  "conformity": [
   0.795,
   0.8625,
   0.85875,
   0.86875,
   0.864375
  ],
  "polarization": [
   0.88,
   0.78,
   0.77,
   0.745,
   0.7425
  ],
  "inertia": [
   0.195,
   0.04,
   0.04,
   0.0125
  ]
 }
}
```
