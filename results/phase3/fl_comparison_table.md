# EIA-930 forecast comparison (Phase 2 baselines vs Phase 3 FL)

| Method | Participation | Pooled MAE (MWh) | Worst BA MAE | frac beat local |
|--------|---------------|------------------|--------------|-----------------|
| LightGBM (centralized champion) | n/a | 269.7 | — | — |
| FL ditto | 20/20 | 524.0 | 1595 | — |
| Local MLP | 20/20 | 527.1 | — | — |
| EIA day-ahead | n/a | 764.9 | — | — |
| Centralized MLP | pooled | 824.5 | — | — |
| FL fedadam | 20/20 | 910.6 | 7057 | — |
| FL fedavg | 20/20 | 910.6 | 7057 | 40% |
| FL fedavg (50% participation) | 10/20 | 951.0 | 7466 | — |
| FL fedprox | 20/20 | 994.6 | 8648 | — |
| Same-hour yesterday | n/a | 1083.4 | — | — |
| Seasonal naive 168h | n/a | 1936.7 | — | — |
