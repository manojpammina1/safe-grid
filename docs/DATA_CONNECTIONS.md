# Data API connections

## Quick check

```powershell
.\make.ps1 connections
```

## What each credential does

| Credential | Probes | Default `eia930_v1` / `eia930_featured` | `source: api` only |
|------------|--------|----------------------------------------|---------------------|
| **EIA_API_KEY** | EIA Open Data v2 metadata | **Not required** — load uses Zenodo/PUDL bulk ZIPs | **Required** |
| **NOAA_API_TOKEN** | NOAA CDO v2 (`/datasets`) | **Not required** — weather uses LCD v2 CSV files | Optional (CDO hourly fallback) |
| **(none)** | LCD v2 sample CSV download | **Required path** — public NCEI URLs, no token | Same |

## Connected vs not connected

### EIA

| | With `EIA_API_KEY` + working API | Without key (default) |
|--|----------------------------------|------------------------|
| **Load source** | Can use `source: api` in config | `source: bulk_csv` (Zenodo) |
| **Data** | Same Form 930 hourly fields | Same underlying EIA data |
| **Reliability** | Often 503/504 on long hourly pulls | Stable after ZIP cache |
| **Speed** | Slow (many API calls) | Fast rebuild (~seconds with cache) |

**Permanent fix for production builds:** keep **bulk_csv** as default. API key is only needed for `source: api` or to patch **December 2024** if you add a newer archive.

### NOAA weather

| | With `NOAA_API_TOKEN` + LCD reachable | Without token |
|--|----------------------------------------|---------------|
| **Primary weather** | LCD v2 yearly CSV per station | Same LCD v2 CSV |
| **CDO probe** | Passes (token valid) | Skipped |
| **Hourly temps** | Real `HourlyDryBulbTemperature` from LCD | Same |
| **Fallback** | NCEI global-hourly JSON (uses token if set) | LCD only; seasonal proxy if LCD fails |

**Permanent fix for weather:** **LCD v2 public CSV** — no token required. Token is for CDO sign-off and JSON fallback only.

## When keys *are* required

1. **`source: api`** in `configs/data/eia930_v1.yaml` → `EIA_API_KEY`
2. **Strict CDO-only weather** (not implemented; LCD is default)
3. **CI / offline** — use `sample_1mo` or pre-built parquet; no keys

## Environment

Copy `.env.example` → `.env`. Never commit `.env`.
