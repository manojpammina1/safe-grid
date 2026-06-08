# EIA-930 forecast comparison (Phase 2 baselines vs Phase 3 FL)

| Method | Participation | Pooled MAE (MWh) | Worst BA MAE | frac beat local |
|--------|---------------|------------------|--------------|-----------------|
| Local MLP | 20/20 | 557.7 ± 11.5 | — | — |
| FL ditto (5-seed) | 20/20 | 567.2 ± 14.8 | — | — |
| LightGBM (centralized champion) | n/a | 571.5 | — | — |
| EIA day-ahead | n/a | 764.9 | — | — |
| FL fedavg (5-seed) | 20/20 | 808.8 ± 35.3 | — | — |
| FL fedavg (50% participation) | 10/20 | 824.4 | 4793 | — |
| FL fedprox | 20/20 | 827.7 | 4853 | — |
| Centralized MLP | pooled | 872.4 | — | — |
| Same-hour yesterday | n/a | 1083.4 | — | — |
| Seasonal naive 168h | n/a | 1936.7 | — | — |
