# Quality report: smoke_ctx262k_coding_20261129_172144

## coding

4 runs; runs with rounds 1..t complete: {'1': 4, '2': 4, '3': 0, '4': 0, '5': 0}

44 replies saved, 48311 generated tokens, 258 gen tok/s overall (first to last reply)

### Call health

| phase | agent | calls | failed_% | retried_% | truncated_% | prompt_too_long | think_tok_mean | gen_tok_mean | gen_tok_p95 |
|---|---|---|---|---|---|---|---|---|---|
| init | generator | 4 | 0.0 | 0.0 | 0.0 | 0 | 388.0 | 594.2 | 705.4 |
| orch | generator | 8 | 0.0 | 0.0 | 0.0 | 0 | 934.1 | 1444.9 | 2098.6 |
| review | correctness | 8 | 0.0 | 0.0 | 0.0 | 0 | 1242.1 | 1421.1 | 3200.1 |
| review | optimality | 8 | 0.0 | 0.0 | 0.0 | 0 | 693.2 | 881.5 | 1158.2 |
| review | readability | 8 | 0.0 | 0.0 | 0.0 | 0 | 768.4 | 966.0 | 1311.3 |
| review | security | 8 | 0.0 | 0.0 | 0.0 | 0 | 811.1 | 1028.2 | 1496.8 |


### Score sanity

| agent | mean by round | std by round | score counts |
|---|---|---|---|
| security | [2.0, 4.25] | [0.71, 0.43] | {1: 1, 2: 2, 3: 1, 4: 3, 5: 1} |
| optimality | [4.0, 5.0] | [0.71, 0.0] | {3: 1, 4: 2, 5: 5} |
| correctness | [3.5, 5.0] | [0.5, 0.0] | {3: 2, 4: 2, 5: 4} |
| readability | [3.5, 4.25] | [0.5, 0.43] | {3: 2, 4: 5, 5: 1} |

Mean max-min spread across agents by round: [2.25, 1.0]  
Share of scores at the scale endpoints by round: [0.125, 0.625]


### Generated code validity

| round | codes | empty | python_parses_% | cpp_syntax_ok_% (sample) | mean_chars |
|---|---|---|---|---|---|
| 1 | 4 | 0 | 100.0 | 100.0 | 660.2 |
| 2 | 4 | 0 | 100.0 | 100.0 | 1618.8 |
| 3 | 4 | 0 | 100.0 | 100.0 | 1764.0 |


CodeQL: 12 codes analysed, 16.7% have at least one alert.
