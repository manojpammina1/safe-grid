# Phase 5 — Communication compression checklist

**Sign-off date:** 2026-06-04 — **COMPLETE** (re-run on normalized+tuned FedAvg)

## Results (20 BA, tuned FedAvg baseline 911 MWh)

| Method | Pooled MAE (MWh) | Upload bytes/round | Savings |
|--------|-----------------:|-------------------:|--------:|
| Dense FedAvg | 911 | 604,320 | 0% |
| **topk:0.1** | **774** | 60,480 | **90%** |
| topk:0.25 | 827 | 151,200 | 75% |
| magnitude:0.5 | 879 | 302,240 | 50% |
| quantize:8 | 947 | 76,500 | 87% |

**Artifact:** `outputs/eia930_fl_compression_sweep/compression_frontier.json`

**Note:** Top-k improves MAE vs dense here likely via mild regularization/sparsity, not because compression inherently improves accuracy.

## Commands

```powershell
.\make.ps1 compression-sweep
.\make.ps1 phase5-complete
```

**Status: COMPLETE**
