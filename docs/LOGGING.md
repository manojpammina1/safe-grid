# Safe-Grid Logging

All pipeline flows log through `safegrid.config.logging_config`.

## Format

```
2026-06-04 12:00:00 | INFO     | safegrid.data.eia930 | [2/20] (10%) Fetching BA PJM
```

## Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` |
| `LOG_TO_FILE` | off | Set `1` to write logs under `LOG_DIR` |
| `LOG_DIR` | `logs/` | Directory for log files |
| `LOG_FILE` | — | Explicit log file path (overrides auto naming) |
| `RUN_NAME` | `safegrid` | Prefix for auto log files |

## Hydra configs

Optional block in any data/experiment config:

```yaml
logging:
  level: INFO
  run_name: eia930_v1
  file: null   # or logs/my_run.log
```

## In new modules

```python
from safegrid.config.logging_config import get_logger, log_step, log_progress

logger = get_logger("data.my_module")

with log_step(logger, "my_task", ba="PJM"):
    ...
    log_progress(logger, i, total, f"Processing item {i}")
```

## Entry points with logging wired

- `scripts/build_data.py`
- `scripts/run_experiment.py`
- `scripts/reproduce.py`
- `scripts/reproduce_multiseed.py`
- `safegrid/data/eia930.py`
- `safegrid/data/builder.py`
- `safegrid/training/trainer.py`
- `safegrid/evaluation/multiseed.py`
- `safegrid/training/tracking.py`

## Examples

```powershell
# Verbose EIA pull with file log
$env:LOG_LEVEL = "DEBUG"
$env:LOG_TO_FILE = "1"
$env:RUN_NAME = "eia930_smoke"
.\make.ps1 build-data -DataConfig eia930_smoke
```

Log file appears under `logs/eia930_smoke_YYYYMMDD_HHMMSS.log`.
