# Economic value — LightGBM vs EIA day-ahead

**Protocol:** fair day-ahead · **Price proxy:** $45.0/MWh (sensitivity below)

| Metric | Value |
|--------|------:|
| EIA day-ahead MAE (MWh) | 764.9 |
| LightGBM MAE (MWh) | 571.5 |
| MAE improvement | 25.3% |
| Error reduction (eval period, MWh) | 30,768,099 |
| Calendar hours in test | 8,039 |
| BAs | 20 |
| Error reduction (annualized portfolio, MWh) | 33,527,621 |
| Value @ $45.0/MWh (annualized) | **$1,508,742,945** |

## Price sensitivity (annualized USD)

| $/MWh | Annualized value |
|------:|----------------:|
| 35.0 | $1,173,466,735 |
| 45.0 | $1,508,742,945 |
| 55.0 | $1,844,019,155 |

Sum of (|error_baseline| - |error_challenger|) over test rows. Annualized by scaling calendar span to 8760 h (multi-BA: use unique timestamps, not row count). Price is a configurable $/MWh proxy.
