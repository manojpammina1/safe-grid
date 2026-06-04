# FL communication compression comparison

| Method | Pooled MAE (MWh) | Upload bytes/round | Comm savings % |
|--------|------------------|--------------------|----------------|
| topk:0.1 | 773.7 | 60,480 | 90.0 |
| quantize:8 | 947.0 | 76,500 | 87.3 |
| topk:0.25 | 827.2 | 151,200 | 75.0 |
| magnitude:0.5 | 878.6 | 302,240 | 50.0 |
| magnitude:0.1 | 936.8 | 543,840 | 10.0 |
| dense_fedavg_phase3 | 910.6 | 604,320 | 0.0 |
| none | 910.6 | 604,320 | 0.0 |
