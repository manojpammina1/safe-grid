# Safe-Grid research code

Complete source-code snapshot of the SAFE-GRID research implementation.

Current study: **Safe-Grid: Input Timing and Cold-Start Transfer in Day-Ahead Load Forecasting**.

The study evaluates input timing and limited-history transfer across 20 U.S. balancing authorities. It includes local and pooled LightGBM, local and pooled residual MLPs, FedAvg, corrected Ditto, donor-excluded cold-start experiments, forecast-weather extraction, and independent numerical scoring.

The selected 30-day hybrid meets the study criterion in both evaluated periods. The 90-day and full-history Ditto criteria fail, and a pooled hybrid has similar short-history accuracy. The study does not establish a distinct federation advantage, formal privacy guarantee, or cyberattack-detection result.

## Install

Python 3.11 or later is required. In a fresh virtual environment:

```bash
python -m pip install -e ".[dev,ml,fl,weather,literature]"
```

Copy `.env.example` to a local `.env` only if credentials are needed. Never commit `.env`. Optional older deep-learning, demonstration and tracking dependencies are listed in `pyproject.toml`.

## Code layout

- `safegrid/`: data processing, features, forecasting models, federated learning, evaluation and research utilities.
- `scripts/`: data collection, validation, frozen evaluation, analysis, benchmark export and document-building tools.
- `configs/`: experiment settings, station mappings and frozen study configuration.
- `tests/`: tests and small fixtures.
- `benchmark/scorer/`: standalone scoring implementation.
- `demo/`: demonstration application and assets.
- `legacy/v1_code/` and `legacy/v1_notebook/`: earlier source implementation.
- `lit_review/`: literature-verification source scripts.
- `docs/`: selected technical documentation and dataset descriptions.

Some historical scripts refer to local runtime tools, files, models or research archives that are separate from source distribution. Presence of a script does not mean its external inputs are bundled here.

## Data and evidence

Processed benchmark data, saved predictions and numerical evidence are not hosted in this code repository. A verified download location for a dataset release associated with this repository is not configured. The code repository URL must not be represented as a dataset download.

Upstream demand archive identified by the study:

https://zenodo.org/records/23856424

NOAA HRRR information:

https://rapidrefresh.noaa.gov/hrrr/

Raw downloads, processed datasets, model checkpoints, credentials and temporary outputs are not stored in this source repository. Historical experiments and the current Paper B protocol are distinct; start with `configs/prereg_b.yaml` and `docs/PAPER_B_PROTOCOL.md` for the latter. Preserve the existing selection and evaluation boundaries when reproducing it.

## Snapshot provenance

Source commit: 82faa44f2ae74d575a1616100adfb665b11065c6

All tracked source paths from that revision are included. Current repository metadata and helper scripts have been updated; `SOURCE_SNAPSHOT.json` records the maintained file hashes. Existing software license notices and upstream institutional data attribution are retained. Manuscript drafts, reviewer correspondence, author forms, research archives and private Git history are outside this public source snapshot. `SOURCE_SNAPSHOT.json` records the file inventory and SHA-256 hashes.

## License

The software retains its Apache-2.0 license. Dataset and third-party attribution requirements are recorded separately in the benchmark documentation.
