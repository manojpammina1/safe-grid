# SAFE-GRID — Verification of commit 27e8e81 and Plan v5

**Reviewed:** `C:\niw\safe-grid\codebase\SAFE-GRID`, branch `1.0.0`, commit `27e8e81` "Fix SAFE-GRID experiment validation and weather alignment" (2026-11-09).

**Method:** code reading only. Tests could not be run here: the review shell has no torch or lightgbm and the repo has no data. The working-tree differences against the commit are line endings only.

---

## 1. Verification result

| v4 item | Status | Evidence / comment |
|---|---|---|
| T0.5 failing test (`predict_quantiles` signature) | **Done** | `safegrid/models/naive.py` now accepts `target_col`. `tests/test_multiseed.py` now writes to `tmp_path`. |
| Weather lag cross-BA leak | **Done** | `add_weather_features(..., group_col="ba_id")`, with a new test in `tests/test_data_loaders.py`. |
| LCD / Global Hourly clock alignment | **Partly done** | New `BA_REPORTING_TIMEZONE` and `LCD_TIMEZONE_BY_WBAN`; UTC handling of the fallback; two offline tests. The claims "MISO = fixed EST" and "Phoenix LCD CSV follows Pacific offsets" are asserted in comments only; they need a regression test on real raw rows (see N3). |
| FL tuning on test (C3) | **Partly done** | `tune_fl_hparams.py` now uses `split="val"`. The outcome-seeking `_score` is unchanged: it still penalises centralized-worse-than-local and `frac<0.30`, which biases selection toward FL. No early stopping or round selection yet. |
| **Ditto (D14)** | **Not correct — blocking** | The personal model now persists across rounds (good). But `fit()` still **returns the personalized parameters for aggregation**: `out_params` is reassigned after the personal pass in `safegrid/federated/flower_client.py`. The new test `test_ditto_carries_each_clients_personalized_weights` asserts `global_params == 31`, which is only true when personal weights are averaged. Correct Ditto gives 2 in that toy setup. The test locks in the bug. |
| 6 unmapped BAs (BPAT, CPLE, LGEE, NEVP, PSCO, SRP) | **Not done** | Still absent from `BA_STATION_WBAN` and `BA_REPORTING_TIMEZONE`, so they still get the seasonal proxy. `allow_proxy_fallback=True` and `noaa_allow_proxy: true` are unchanged. |
| DUK 78.76% proxy | **Not done** | — |
| **PACE station** | **New issue** | The comment now says WBAN 24157 is **Spokane**. PacifiCorp East is mainly Utah/Wyoming/Idaho, so Salt Lake City is the natural anchor. **[Not verified]** The SLC WBAN must be checked by the agent (commonly listed as 24127). The dataset card also mislabels 24157 as Salt Lake City. |
| D2' UTC calendar and timestamp-based lags | **Not done** | Demand lags are still row shifts. The new comment in `join_weather_to_load` acknowledges that exact transition-hour matching "requires a UTC rebuild". |
| D5' remove `demand_forecast` input | **Not done** | `configs/forecast_task.yaml` unchanged |
| Realized-weather tiers (T0/T1/T-oracle), HRRR | **Not done** | — |
| D17 matched epochs | **Not done** | — |
| Data rebuild through 2026-10 / new splits | **Not done** | `configs/data/eia930_featured.yaml` still ends `2024-11-30`; Zenodo pin unchanged. |
| T0.1–T0.4 consolidation (publication code, `.gitattributes`) | **Not done in this copy** | `legacy/v1_code/publication/` is absent here and there is no `.gitattributes`. Either the Desktop copy is still canonical, or these steps were skipped. **[AUTHOR]** confirm which. |
| `results/` | Unchanged | All committed results predate the fixes and remain invalid. |

**Bottom line:** 3 of roughly 14 planned items are done, 2 are partly done, 1 is broken (Ditto), and the rest are not started. No result is regenerated yet.

---

## 2. Required corrections to 27e8e81

### N1 — Ditto upload (blocking)

In `LoadForecastClient.fit`:

```python
loss = self.model.fit_arrays(...)            # pass 1: global copy w_k, starts from the broadcast
global_out = [p.copy() for p in self.model.get_parameters()]
if self.mode == "ditto":
    start = self._local_params if self._local_params is not None else global_out
    self.model.set_parameters(start)
    self.model.fit_arrays(..., global_params=self._global_params, config=personal_cfg, ...)
    self._local_params = [p.copy() for p in self.model.get_parameters()]
return global_out, self.arrays.n_train, metrics   # upload w_k, never v_k
```

- Set `bytes_up` from `global_out`.
- `get_parameters()` in ditto mode must also return the global copy for the Flower path. Evaluation keeps using `local_params_by_ba`.
- Rewrite the toy test so the expected global equals the mean of pass-1 results. In the current toy setup, round 1 global = 1 and round 2 global = 2.
- Add an assertion that the personal weights differ from the uploaded weights.
- Add a test that a very large λ makes the personal model approximately equal to the global model.

### N2 — Selection score

- Replace `_score` with a pre-registered validation objective: median per-BA validation nMAE of the arm being tuned, without gates.
- Tune each arm (local, centralized, FedAvg, Ditto) separately on its own validation score.

### N3 — Timezone evidence

Add `tests/data/` fixtures with 3–5 real raw LCD and EIA rows around both 2024 DST transitions for MISO, AZPS and one Eastern BA. Assert the joined UTC instants. If a claim cannot be shown with raw rows, remove the override.

### N4 — Stations and time zones for the remaining BAs

- Add BPAT, CPLE, LGEE, NEVP, PSCO and SRP to `BA_STATION_WBAN` (stations proposed in v4 §5.1, after **[AUTHOR]** approval) and to `BA_REPORTING_TIMEZONE`.
- Fix PACE (Salt Lake City; verify the WBAN) and DUK coverage.
- Set `allow_proxy_fallback=False` and `noaa_allow_proxy: false`.
- The build must fail if any BA is proxy-filled or has more than 2% missing temperature.
- Update the dataset card.

---

## 3. Plan v5 — remaining work, in order

**Step 1 — Consolidate (½ day). [AUTHOR] confirms the canonical checkout.**
- Do T0.1–T0.4 from v4: back up the Desktop folder; commit `legacy/v1_code/publication/` on branch `paper-a-daily` with a hash check against its manifest; add `.gitattributes` and renormalize; put the pilot CLI on its own branch.
- Then use one checkout only.

**Step 2 — Fix the current commit (1 day).**
- N1–N4 above.
- `pytest -q` must pass fully; report the counts.

**Step 3 — Data and protocol (2–3 days).**
- D2': UTC calendar and timestamp lags. D5': `demand_forecast` out of all inputs. Tiers T0 and T-oracle. D17: matched epochs plus validation early stopping for every neural arm. D18: sealing guard.
- Move the Zenodo record to 23856424 (v99.0.0) in config; set `end: 2026-10-31`.
- Rebuild and produce a per-BA coverage report for 2025 and 2026. Apply the pre-registered exclusion rule (> 5% missing hours in any split).
- Splits: train 2022-01-08 → 2023-12-31; validation 2024; holdout H1 = 2025 (sealed); H2 = 2026-01 → 2026-10 (sealed).

**Step 4 — T1 weather (2–4 days, can run in parallel with step 5).**
- HRRR 12Z on day D, 2 m temperature at station coordinates, with `issue_time` and `lead_h` stored.
- Document the observed HRRR availability latency **[Not verified]**.
- If this cannot be done reliably, the paper reports T0 and T-oracle only.

**Step 5 — Gate run on validation (≤ 1 hour).**
- Arms: seasonal naive, local LightGBM, local MLP, pooled MLP, FedAvg, corrected Ditto. Tier T0, 1 seed.
- Gate as in v4 §5.4. Report per-BA nMAE, harm share and the budget table.

**Step 6 — Pre-register.**
- Write `configs/prereg_b.yaml` (v4 §5.5) and hash it. **[AUTHOR]** approves.

**Step 7 — Full runs.**
- E1 and E2 selection on validation; then a single scoring pass on H1, then H2. E3 only if E1 shows FL is competitive.

**Step 8 — Paper A in parallel after step 1.**
- Plan v2: S4 reproduction, A1–A4, B1–B4, C, D, E.

**Step 9 — Paper B writing.**
- v4 §5.6 and v3 §4.5. Remove DP and economic value (D13).
- Run `check_numbers`, verify references, archive with a DOI after owner consent.

---

## 4. Agent brief (paste)

```text
Repository: confirm with the author which checkout is canonical (Desktop Freevidya\SAFE-GRID or C:\niw\safe-grid\codebase\SAFE-GRID); work only there.
Read in C:\niw\safe-grid: "SAFE-GRID Verification of 27e8e81 and Plan v5.md", "SAFE-GRID Final Plan v4.md".
Do, in order, with one commit per item and no pushes:
1) v4 Task T0.1–T0.4 (backup, commit legacy/v1_code/publication on branch paper-a-daily with hash check vs its manifest, .gitattributes + renormalize, pilot CLI to its own branch).
2) v5 N1 (Ditto: upload the global copy, never the personal model; rewrite the toy test so round-2 global = 2; add the personal≠uploaded and large-lambda tests).
3) v5 N2 (validation objective without gates).
4) v5 N3 (raw-row DST fixtures for MISO, AZPS, one Eastern BA; remove any timezone override you cannot prove).
5) v5 N4 only for code structure: add the six BAs to BA_REPORTING_TIMEZONE; add the stations from v4 §5.1 behind a config flag set to false until the author approves; look up and report the correct Salt Lake City WBAN/GHCN ID for PACE with its NCEI source; set allow_proxy_fallback default to False; make the build fail on any proxy fill.
Then run pytest -q and report counts, failures, and every changed file. Do not rerun experiments or modify results/.
Never invent IDs or values; write UNKNOWN with the reason.
```

After that report, the next brief covers step 3 (rebuild and protocol) and the gate run.
