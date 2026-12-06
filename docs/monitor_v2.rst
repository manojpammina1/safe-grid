SAFE-GRID Shadow Monitor V2
===========================

Engineering prototype for Manoj Pammina's cybersecurity PhD scoping meeting.
This is a measurement and demonstration system, not a proven defense or grid controller.

Current authorization: PASSIVE ONLY
-----------------------------------

UPDATE: all monitoring is now STOPPED at the user's request pending discussion
with Professor Wang. The two Windows tasks are disabled and the dashboard server
is stopped. No further collection, forecasting, scoring or training is authorized
until Manoj explicitly asks to resume. Existing captures/results are preserved.
The previous operating instructions below are historical until that authorization.

At the user's request, all attack/fault simulations are disabled pending their
professor's approval AND subsequent explicit user authorization. No simulation
is scheduled. The dashboard has no simulation controls or historical attack
replay controls. The temperature perturbation function and the canonical legacy
experiment entry points fail closed before running. Historical code/results are
preserved; their existence is not authorization to run them. Earlier guides and
acceptance records describe the pre-restriction build and are historical.

Public-data collection, ordinary forecasts using unaltered inputs, and comparison
with observed demand continue. "dispatch" in the monitor CLI is only the job
dispatcher for forecasts/scoring; it sends no commands to an electricity grid.

Start
-----

Double-click ``C:\Users\manoj\Desktop\PhD\safegrid_live_monitor\START_SAFE_GRID_V2.cmd``.
Open http://127.0.0.1:8502. The server listens only on the local loopback interface.
The six tabs cover readiness, evidence, data quality/revisions, forecasts, isolated
shadow tests, and a beginner-friendly learning walkthrough.

Canonical source: ``safegrid/monitor/`` in the SAFE-GRID checkout.
Separate V2 state: ``outputs/live_monitor_v2/``. Set SAFEGRID_MONITOR_STATE to an
absolute new directory for a separate deployment. Never point V2 at the V1 database.
The original V1 code, database and captures are backed up in
``outputs/live_monitor_v2_backup/V1_original.zip`` with SHA-256 receipts.
The original monitor database and raw_snapshots are preserved in place.

Operations from the canonical repository
---------------------------------------

::

  .venv/Scripts/python.exe -m safegrid.monitor.cli collect
  .venv/Scripts/python.exe -m safegrid.monitor.cli preview --ba DUK
  .venv/Scripts/python.exe -m safegrid.monitor.cli dispatch
  .venv/Scripts/python.exe -m safegrid.monitor.cli audit
  .venv/Scripts/python.exe -m safegrid.monitor.cli export --output outputs/public-evidence-UNIQUE.zip
  .venv/Scripts/python.exe -m safegrid.monitor.cli backup --output outputs/private-backup-UNIQUE.zip

Use a new output filename; exports and backups do not overwrite existing files.
The private backup contains the local decryption key. Do not publish it.
Restore a private ZIP into a NEW empty directory, set SAFEGRID_MONITOR_STATE to
that directory and run audit before using it. Never overlay a running ledger.
SQLite backups use the online backup API; do not copy only the live .sqlite file
while WAL writes are active. Public exports omit original EIA bodies because
they can echo API credentials; normalized observations, hashes and forecast
manifests remain available. Model bundles are trusted local joblib files; do not
load arbitrary downloaded joblib files. Public exports include code and models
for review but do not independently prove the redacted EIA response contents.

Install dependencies with ``pip install -e .[monitor]``. OpenSSL must be installed
and runnable. V2 discovers Git for Windows OpenSSL or the executable on PATH.
Pinned FreeTSA root/TSA certificates and their SHA-256 pins are versioned in
configs/monitor_trust, downloaded from the official provider's HTTPS endpoints.
Only an independently reviewed trust-bundle change should replace these files.

Scheduling
----------

``scripts/setup_monitor_v2_scheduler.ps1 -Install`` registers separate V2 tasks:
collector every hour, dispatcher every five minutes. It preserves existing tasks.
The dispatcher computes each BA's LOCAL target day and runs at 23:40-23:50,
with a 23:55 cutoff. The five-minute buffer allows computation and TSA anchoring.
Completion is recorded after anchoring. Late runs are never backdated; official
sealed runs are unique per BA, target and protocol. Missed deadlines are logged.
Preview runs are always Preview, regardless of when their timestamp was obtained.
Tasks use the current interactive user; they require the workstation to be on
and logged in. Sleep/logoff/network outage can cause gaps. No wake timer or
credentials are installed. Task registration is engineering collection, not
the start of a confirmatory dissertation holdout. Check Get-ScheduledTaskInfo
and the dashboard after a reboot. There are no outbound alert messages.

Evidence model
--------------

* UTC microseconds internally; timezone-aware local target calendars have 23,
  24 or 25 distinct UTC hours. EIA period is hour-ending UTC, shifted back 1h.
* EIA exact response bytes are locally encrypted; weather index/GRIB ranges and
  METAR response bytes are retained. SHA-256 hashes refer to original bytes,
  before gzip or encryption. HTTP error URLs and API keys never enter the ledger.
* Unknown publication times remain NULL. HTTP Last-Modified is not a TSA receipt.
* Each immutable receipt binds payload hash, source, capture times and parser
  metadata. A sorted batch manifest is timestamped (not one TSA call per field).
* RFC 3161 is parsed with asn1crypto. OpenSSL verifies CMS signature, trust chain,
  timestamp EKU, request imprint and nonce. Malformed or rejected tokens Failed;
  unavailable transport/verifier Unknown. Failed response bytes are retained.
* Signed TSA accuracy is required for an independent upper deadline bound.
  Current FreeTSA responses omit it, so independent precision remains Unknown.
  Sealed means integrity-sealed under the TRUSTED COLLECTOR CLOCK assumption;
  it is not an unconditional cryptographic proof of midnight receipt.
* No CRL/OCSP revocation check or hardware-backed collector attestation is supplied.
  SQLite triggers prevent accidental UPDATE/DELETE, not a file-owner attacker.
  WAL enables concurrent readers; external anchors detect changed evidence on audit.

Forecast and scoring contract
-----------------------------

The V2 release is separate from the paper models. It fits two local direct
5/6-quantile LightGBM models per BA on 2022/23 with 2024 validation early stopping.
Raw reported demand is screened using a positive/finite check and a fixed upper
threshold 3 times each BA's training Q99.5. This heuristic is not a physical bound.
Flagged targets/lags are excluded, not repaired with retrospective adjusted values.
Training reconstructs exact UTC lags. Live inference uses exact source timestamps
and actual receipt cutoffs; short 24/48h lags may use the declared exact weekly
fallback. Missing weekly history skips that BA explicitly. No nearest lookup,
backward filling or terminal weather filling is allowed.

HRRR leads are derived from the full target calendar, including western evening
hours. Both newest and previous COMPLETE extended runs are retained. Byte-range
responses, GRIB identity/units/issue/validity/grid are validated. IFS is a separate
weather reference with declared interpolation between bracketing 3h forecasts.
METAR observations are not tomorrow's model inputs. Future-dated observations
are quarantined. Different producers are not assumed statistically independent.

Policies: Fresh, Cached, No-weather, 50:50 Cached/No-weather Hedge, conservative
hourly maximum Robust-envelope, and a generic ExtraTrees action selector.
ExtraTrees uses candidate summaries/calendar, trained on 2024 Jan/Apr/Jul and
checked on October; base-model early stopping also used 2024, so the October
check is a development sanity check, not a pristine held-out performance claim.
The selector has no relabeled GFS-to-IFS feature and is not a novel defense.
Missing actions are omitted, never silently substituted as if measured.

Each output manifest contains prediction VALUES, feature vectors, exact EIA
observation IDs/values/receipts, weather vectors, model/protocol/code hashes,
fallback reasons, and actual start/computation times. The output is timestamped.
Models are hash checked before loading. Forecast and receipt manifests can be
reverified with audit. The trusted collector remains responsible for parsing
and honest capture times; cryptography does not authenticate weather truth.

Scoring uses explicitly selected V2 forecast runs and label observation IDs.
It freezes labels as of +24h, +72h and +7d after target-day end. These remain
provisional; maturity does not mean final truth. Comparisons use matched hours,
show expected DST-aware coverage, and label partial days without a daily ranking.
5:1 loss is weighted MW-h, not dollars, reserves or actual dispatch. Historical
RTS-GMLC replay is separately labeled and filtered to the chosen BA/day/scenario.

Deployment limits and next research
----------------------------------

V2 is ready for an engineering advisor demonstration after acceptance checks.
Multi-week reliability, actual forthcoming labels, and prospective performance
cannot be manufactured by running a script today. Observe at least 2-4 weeks,
review gaps/revisions/storage and preserve the entire development record.
No new dissertation holdout is started or scored automatically.

Research still needs an advisor-approved threat model, a defense beating simple
matched-information controls, a genuinely untouched preregistered evaluation,
and power-systems review of decision costs. Single-station spatial coverage,
source-distribution/cycle transfer, collector trust and TSA precision remain
explicit limits. A signed-source compromise is simulated; public NOAA feeds are
not claimed to supply per-value source signatures or verified attack labels.

Sources
-------

RFC 3161: https://www.rfc-editor.org/rfc/rfc3161.html
FreeTSA verification/certificates: https://freetsa.org/index_en.php
FreeTSA public limit (1 request/sec/IP, best effort): https://freetsa.org/freetsa.html
EIA concepts and data limitations: https://www.eia.gov/electricity/930-content/about.html
EIA API: https://www.eia.gov/opendata/documentation.php
NOAA HRRR: https://registry.opendata.aws/noaa-hrrr-pds/
ECMWF Open Data: https://www.ecmwf.int/en/forecasts/datasets/open-data
METAR API: https://aviationweather.gov/data/api/
SQLite WAL: https://www.sqlite.org/wal.html
Professor Wang: https://cci.charlotte.edu/directory/weichao-wang/
