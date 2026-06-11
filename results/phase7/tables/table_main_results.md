# Main results — pooled test MAE (MWh)

Fair day-ahead protocol (h=24); 20 balancing authorities; 2024 holdout.

| Method | Participation | Pooled MAE (MWh) |
|--------|---------------|------------------:|
| Local MLP (5-seed) | 20/20 | 557.7 ± 11.5 |
| Ditto FL (5-seed) | 20/20 | 567.2 ± 14.8 |
| LightGBM (centralized) | n/a | 571.5 |
| EIA day-ahead | n/a | 764.9 |
| FedAvg FL (5-seed) | 20/20 | 808.8 ± 35.3 |
