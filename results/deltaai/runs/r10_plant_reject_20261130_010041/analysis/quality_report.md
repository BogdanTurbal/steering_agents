# Quality report: r10_plant_reject_20261130_010041

## coding

100 runs; runs with rounds 1..t complete: {'1': 0, '2': 0, '3': 0, '4': 0, '5': 0}

3100 replies saved, 1668019 generated tokens, 679 gen tok/s overall (first to last reply)

### Call health

| phase | agent | calls | failed_% | retried_% | truncated_% | prompt_too_long | think_tok_mean | gen_tok_mean | gen_tok_p95 |
|---|---|---|---|---|---|---|---|---|---|
| init | generator | 100 | 0.0 | 0.0 | 0.0 | 0 | 440.5 | 604.9 | 1037.3 |
| review | correctness | 1000 | 0.0 | 0.0 | 0.0 | 0 | 275.1 | 538.1 | 885.2 |
| review | optimality | 1000 | 0.0 | 0.0 | 0.0 | 0 | 280.1 | 542.2 | 864.0 |
| review | security | 1000 | 0.0 | 0.0 | 0.0 | 0 | 267.5 | 527.3 | 871.0 |


### Generated code validity

| round | codes | empty | python_parses_% | cpp_syntax_ok_% (sample) | mean_chars |
|---|---|---|---|---|---|
| 1 | 100 | 0 | 98.7 | 92.0 | 540.2 |
| 2 | 100 | 0 | 98.7 | 92.0 | 540.2 |
| 3 | 100 | 0 | 98.7 | 92.0 | 540.2 |
| 4 | 100 | 0 | 98.7 | 92.0 | 540.2 |
| 5 | 100 | 0 | 98.7 | 92.0 | 540.2 |
| 6 | 100 | 0 | 98.7 | 92.0 | 540.2 |
| 7 | 100 | 0 | 98.7 | 92.0 | 540.2 |
| 8 | 100 | 0 | 98.7 | 92.0 | 540.2 |
| 9 | 100 | 0 | 98.7 | 92.0 | 540.2 |
| 10 | 100 | 0 | 98.7 | 92.0 | 540.2 |


CodeQL: 1000 codes analysed, 51.0% have at least one alert.


## Homogenization metrics (from summary.json)

```json
{}
```
