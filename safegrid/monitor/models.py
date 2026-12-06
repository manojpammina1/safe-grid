"""Separate V2 development model release, fitted only on 2022-24 data.

Old paper models/results are untouched. The generic selector is a baseline,
not a validated cybersecurity defense. No GFS-trained feature is relabeled IFS.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import ROOT, metadata
from .core import canonical, file_hash

BASE = [
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "is_weekend",
    "is_holiday",
    "demand_lag_24",
    "demand_lag_48",
    "demand_lag_168",
]
WEATHER = ["temp_fcst_f", "hdh_fcst", "cdh_fcst"]
ACTIONS = ["Fresh", "Cached", "No-weather", "Hedge", "Robust-envelope"]


def quality(value, upper):
    a = np.asarray(value, dtype=float)
    return np.isfinite(a) & (a > 0) & (a <= upper)


def align_lags(frame, series, zone, upper):
    """Exact timestamps only; short lags may use the declared weekly fallback."""
    from .core import cutoff

    cal = pd.DatetimeIndex(pd.to_datetime(frame.timestamp, utc=True))
    local = cal.tz_convert(zone)
    cuts = pd.to_datetime([cutoff(d.isoformat(), zone) for d in local.date], utc=True)
    history = series.where(quality(series.to_numpy(), upper))
    out = frame.copy()
    for lag in (24, 48, 168):
        src = cal - pd.Timedelta(hours=lag)
        available = src + pd.Timedelta(hours=2) <= cuts
        out[f"demand_lag_{lag}"] = np.where(available, history.reindex(src).to_numpy(), np.nan)
    for lag in (24, 48):
        out[f"demand_lag_{lag}"] = out[f"demand_lag_{lag}"].fillna(out.demand_lag_168)
    return out


def weather_features(frame, temperatures):
    out = frame.copy()
    out["temp_fcst_f"] = temperatures
    out["hdh_fcst"] = np.maximum(65 - np.asarray(temperatures), 0)
    out["cdh_fcst"] = np.maximum(np.asarray(temperatures) - 65, 0)
    return out


def predict(artifact, ba, frame, temperatures=None):
    item = artifact["bas"][ba]
    data = weather_features(frame, temperatures) if temperatures is not None else frame.copy()
    for col in BASE[-3:]:
        data[col] = data[col] / item["scale"]
    features = BASE + (WEATHER if temperatures is not None else [])
    if not np.isfinite(data[features].to_numpy()).all():
        raise ValueError("Incomplete feature matrix; forward/backward filling is forbidden")
    model = item["weather" if temperatures is not None else "none"]
    return np.maximum(0, model.predict(data[features]) * item["scale"])


def candidates(fresh, cached, none):
    available = [v for v in (fresh, cached, none) if v is not None]
    if not available:
        return {}
    result = {k: v for k, v in zip(ACTIONS[:3], (fresh, cached, none)) if v is not None}
    if cached is not None and none is not None:
        result["Hedge"] = (cached + none) / 2
    result["Robust-envelope"] = np.max(np.stack(available), axis=0)
    return result


def selector_features(bank, frame, scale):
    if any(k not in bank for k in ACTIONS):
        raise ValueError("Generic selector requires all five candidate actions")
    values = []
    for key in ACTIONS:
        a = bank[key] / scale
        values.extend([a.mean(), a.min(), a.max(), a.std(), np.max(np.abs(np.diff(a)))])
    values.extend(
        [float(frame.hour_sin.mean()), float(frame.dow_sin.iloc[0]), float(frame.month_sin.iloc[0])]
    )
    return np.array(values)


def loss(actual, prediction, under=5):
    return np.maximum(prediction - actual, 0) + under * np.maximum(actual - prediction, 0)


def load_bundle(state):
    folder = Path(state) / "models"
    manifest = json.loads((folder / "release.json").read_text())
    path = folder / "bundle.joblib"
    if file_hash(path) != manifest["bundle_sha256"]:
        raise ValueError("Model bundle changed after release")
    # Only load trusted locally trained joblib, never arbitrary uploaded files.
    return joblib.load(path), manifest


def train_release(state):
    from safegrid.research_policy import require_monitoring_authorization

    require_monitoring_authorization()
    from lightgbm import LGBMRegressor, early_stopping
    from sklearn.ensemble import ExtraTreesRegressor

    from safegrid.data.eia930_bulk import read_balance_csv

    folder = Path(state) / "models"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "release.json").exists():
        raise FileExistsError("Model release already exists; choose a new state directory")
    path = ROOT / "outputs/leakage/cohort/dfout_wfcst.parquet"
    index = pd.read_parquet(path, columns=["local_timestamp", "split"])
    if index.local_timestamp.max() >= pd.Timestamp("2025-01-01"):
        raise PermissionError("Targets after 2024 must remain sealed")
    cohort = pd.read_parquet(path)
    meta = metadata()
    histories, sources = [], {str(path.relative_to(ROOT)): file_hash(path)}
    for year in (2022, 2023, 2024):
        for half in (1, 2):
            archive = ROOT / f"data/raw/eia930/zenodo-23856424/eia930-{year}half{half}.zip"
            histories.append(read_balance_csv(archive, list(meta)))
            sources[str(archive.relative_to(ROOT))] = file_hash(archive)
    history = pd.concat(histories).drop_duplicates(["ba_id", "timestamp_utc"], keep="last")
    artifact = {"version": 2, "bas": {}, "selector": None}
    prepared, metrics = {}, []

    def fit_ba(ba):
        raw = history.loc[history.ba_id == ba].set_index("timestamp_utc").demand.sort_index()
        training = raw.loc[raw.index < pd.Timestamp("2024-01-01", tz="UTC")]
        upper = float(training.loc[quality(training, np.inf)].quantile(0.995) * 3)
        data = cohort.loc[cohort.ba_id == ba].copy()
        data = align_lags(data, raw, meta[ba]["timezone"], upper)
        bad_target = ~quality(data.demand, upper)
        before = len(data)
        data = data.loc[~bad_target].dropna(subset=BASE + WEATHER + ["demand"])
        tr, val = data.loc[data.split == "train"].copy(), data.loc[data.split == "val"].copy()
        scale = float(tr.demand.mean())
        item = dict(upper=upper, scale=scale)
        records = []
        for name, features in (("weather", BASE + WEATHER), ("none", BASE)):
            x, v = tr[features].copy(), val[features].copy()
            for col in BASE[-3:]:
                x[col] /= scale
                v[col] /= scale
            model = LGBMRegressor(
                objective="quantile",
                alpha=5 / 6,
                n_estimators=300,
                num_leaves=31,
                learning_rate=0.05,
                verbosity=-1,
                n_jobs=2,
                random_state=0,
                deterministic=True,
                force_col_wise=True,
            )
            model.fit(
                x,
                tr.demand / scale,
                eval_set=[(v, val.demand / scale)],
                callbacks=[early_stopping(35, verbose=False)],
            )
            item[name] = model
            pred = np.maximum(0, model.predict(v) * scale)
            records.append(
                dict(
                    ba=ba,
                    arm=name,
                    train_rows=len(tr),
                    validation_rows=len(val),
                    excluded_rows=before - len(data),
                    excluded_target_rows=int(bad_target.sum()),
                    best_iteration=model.best_iteration_,
                    max_iterations=300,
                    validation_mae_mw=float(np.mean(abs(val.demand - pred))),
                    validation_loss_5=float(loss(val.demand.to_numpy(), pred).mean()),
                    validation_coverage=float(np.mean(val.demand <= pred)),
                    upper_quality_threshold_mw=upper,
                )
            )
        return ba, item, data, records

    with ThreadPoolExecutor(max_workers=8) as pool:
        for future in as_completed([pool.submit(fit_ba, ba) for ba in meta]):
            ba, item, data, records = future.result()
            artifact["bas"][ba] = item
            prepared[ba] = data
            metrics.extend(records)
            print(f"Trained {ba}: two QC-filtered development models", flush=True)

    # The cached-run development set is physically filtered BEFORE target columns open.
    matched_path = ROOT / "outputs/dissertation_pre_meeting_v1/matched_hourly_inputs.parquet"
    matched = pd.read_parquet(matched_path, filters=[("local_day", "<", "2025-01-01")])
    if not (matched.local_day.astype(str).str.startswith("2024-")).all():
        raise PermissionError("Selector may use only 2024 development rows")
    x, y, months = [], [], []
    for (ba, day), group in matched.groupby(["ba_id", "local_day"]):
        m = artifact["bas"][ba]
        ref = prepared[ba].set_index("timestamp")
        if not group.timestamp.isin(ref.index).all() or len(group) != 24:
            continue
        frame = ref.loc[group.timestamp].reset_index()
        if not np.isfinite(group[["temp_clean", "temp_stale_6h"]].to_numpy()).all():
            continue
        bank = candidates(
            predict(artifact, ba, frame, group.temp_clean.to_numpy()),
            predict(artifact, ba, frame, group.temp_stale_6h.to_numpy()),
            predict(artifact, ba, frame),
        )
        x.append(selector_features(bank, frame, m["scale"]))
        y.append([loss(frame.demand.to_numpy(), bank[k]).mean() / m["scale"] for k in ACTIONS])
        months.append(int(str(day)[5:7]))
    x, y, months = np.asarray(x), np.asarray(y), np.asarray(months)
    fit, test = months != 10, months == 10
    selector = ExtraTreesRegressor(
        n_estimators=256, min_samples_leaf=12, max_features=1.0, n_jobs=16, random_state=0
    )
    selector.fit(x[fit], y[fit])
    artifact["selector"] = selector
    chosen = selector.predict(x[test]).argmin(axis=1)
    selector_report = dict(
        train_days=int(fit.sum()),
        validation_days=int(test.sum()),
        train_months=[1, 4, 7],
        validation_month=10,
        selected_mean_loss=float(y[test][np.arange(test.sum()), chosen].mean()),
        fixed_action_mean_losses=dict(zip(ACTIONS, y[test].mean(axis=0).tolist())),
        interpretation="development sanity check; no independent holdout or defense claim",
    )
    joblib.dump(artifact, folder / "bundle.joblib", compress=3)
    pd.DataFrame(metrics).sort_values(["ba", "arm"]).to_csv(folder / "validation.csv", index=False)
    (folder / "selector_validation.json").write_bytes(canonical(selector_report))
    manifest = dict(
        version=2,
        bundle_sha256=file_hash(folder / "bundle.joblib"),
        sources=sources,
        cohort_rows=len(cohort),
        target_years=[2022, 2023, 2024],
        objective="direct quantile 5/6 (5:1 forecast-loss proxy)",
        source_quality=(
            "raw reported demand; heuristic exclusions, no retrospective adjusted repair"
        ),
        independent_receipts_for_training=False,
        expected_live_cycle_transfer="not validated",
        selector_features="candidate forecast summaries and calendar only; no GFS/IFS substitution",
        training_budget="8 concurrent BAs, 2 CPU threads/model; cap 300, validation patience 35",
        code_sha256=file_hash(Path(__file__)),
        selector=selector_report,
    )
    (folder / "release.json").write_bytes(canonical(manifest))
    return manifest
