"""Exploratory evidence-conditioned policies with strict pre-deadline features.

This is a control experiment, not a claim of a new algorithm. Parameters and
selectors use 2024 only; already-exposed 2025/26 are diagnostic evaluation.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from safegrid.evaluation.frozen_models import predict_frozen
from safegrid.features.weather import hdh_cdh
from safegrid.pilot.provenance_control import receipt_experiment

ACTIONS = ["fresh", "cached", "none", "hedge", "robust"]
SCENARIOS = [
    "clean",
    "fresh_neg2",
    "fresh_pos2",
    "fresh_neg4",
    "fresh_pos4",
    "persistent_neg2",
    "both_products_neg2",
    "adaptive_direction",
    "benign_missing",
    "withheld",
    "late",
    "rollback",
    "gfs_outage",
    "all_weather_missing",
]
FEATURES = [
    "fresh_gfs_f",
    "cached_gfs_f",
    "fresh_cached_f",
    "signed_gfs_f",
    "signed_cached_f",
    "decision_sensitivity",
    "none_sensitivity",
    "fresh_available",
    "cached_available",
    "gfs_available",
    "fresh_level_f",
    "cached_level_f",
    "month_sin",
    "month_cos",
    "is_weekend",
    "lag_level",
]


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")


def weather_predict(artifact, frame, temp):
    f = frame.copy()
    f["temp_fcst_f"] = np.asarray(temp)
    f["hdh_fcst"], f["cdh_fcst"] = hdh_cdh(f.temp_fcst_f)
    return predict_frozen(artifact, f)


def fixed_origin_weather(root, out, frame):
    """Join by issuance day AND valid instant, never by valid instant alone."""
    source_folder = Path(json.loads((out / "input_manifest.json").read_text())["source_folder"])
    groups = []
    changed = []
    availability = []
    for day, rows in frame.groupby("local_day", sort=True):
        rows = rows.copy()
        origin = (pd.Timestamp(day) - pd.Timedelta(days=1)).strftime("%Y%m%d")
        fresh = pd.read_parquet(root / f"data/raw/hrrr/points/{origin}.parquet")
        fresh = fresh.set_index(["ba_id", "valid_time_utc"])
        if fresh.index.has_duplicates:
            raise ValueError("Duplicate fresh issuance/BA/valid instant")
        idx = pd.MultiIndex.from_arrays([rows.ba_id, rows.timestamp])
        temp = fresh.temp_fcst_f.reindex(idx).to_numpy()
        fresh_deadline = pd.DatetimeIndex(rows.forecast_origin_utc)
        for key in ["issue_time_utc", "last_modified_utc"]:
            times = pd.to_datetime(fresh[key].reindex(idx).to_numpy(), utc=True)
            if (times > fresh_deadline).any():
                raise ValueError(f"Fresh HRRR {key} violates deadline for {day}")
        changed.append(
            {
                "local_day": day,
                "fresh_changed": int(np.sum(~np.isclose(temp, rows.temp_clean))),
                "hours": len(rows),
            }
        )
        rows["temp_clean"] = temp
        if day.startswith("2024"):
            data = [
                json.loads(p.read_text())
                for p in sorted((out / "weather/hrrr06").glob(origin + "_*.json"))
            ]
            stale = pd.DataFrame(
                [
                    {"ba_id": ba, "timestamp": pd.Timestamp(d["valid_time_utc"]), "temp": value}
                    for d in data
                    for ba, value in d["points_f"].items()
                ]
            )
        else:
            stale = pd.read_parquet(source_folder / f"hrrr_cache/{origin}_stale.parquet")
            stale = stale[stale.cycle == 6].rename(
                columns={"valid_time_utc": "timestamp", "temp_fcst_f": "temp"}
            )
        stale = stale.set_index(["ba_id", "timestamp"])
        if stale.index.has_duplicates:
            raise ValueError("Duplicate stale issuance/BA/valid instant")
        values = stale.temp.reindex(idx).to_numpy()
        changed[-1]["cached_changed_or_missing"] = int(
            np.sum(~np.isclose(values, rows.temp_stale_6h, equal_nan=True))
        )
        rows["temp_stale_6h"] = values  # no filling or horizon extrapolation
        data = [
            json.loads(p.read_text())
            for p in sorted((out / "weather/gfs12").glob(origin + "_*.json"))
        ]
        if len(data) != 11:
            raise ValueError(f"Incomplete GFS cache for {day}: {len(data)}")
        rows["temp_gfs"] = np.nan
        for ba, subset in rows.groupby("ba_id"):
            data = sorted(data, key=lambda d: d["lead"])
            x = np.array([pd.Timestamp(d["valid_time_utc"]).value for d in data], dtype=np.float64)
            q = subset.timestamp.astype("int64").to_numpy(dtype=np.float64)
            if q.min() < x.min() or q.max() > x.max():
                raise ValueError("GFS interpolation would extrapolate")
            rows.loc[subset.index, "temp_gfs"] = np.interp(q, x, [d["points_f"][ba] for d in data])
            deadline = pd.Timestamp(subset.forecast_origin_utc.iloc[0])
            latest = max(pd.Timestamp(d["last_modified_utc"]) for d in data)
            availability.append(
                {
                    "ba_id": ba,
                    "local_day": day,
                    "deadline": deadline,
                    "latest_archive_last_modified": latest,
                    "archive_before_deadline": latest <= deadline,
                    "historical_receiver_receipt": "UNKNOWN",
                }
            )
            if latest > deadline:
                rows.loc[subset.index, "temp_gfs"] = np.nan
        groups.append(rows)
    pd.DataFrame(changed).to_csv(out / "issuance_join_audit.csv", index=False)
    pd.DataFrame(availability).to_csv(out / "gfs_availability.csv", index=False)
    result = pd.concat(groups).sort_values(["ba_id", "timestamp"]).reset_index(drop=True)
    result["usable"] = np.isfinite(result[["temp_clean", "temp_stale_6h", "temp_gfs"]]).all(axis=1)
    result["day_usable"] = result.groupby(["ba_id", "local_day"]).usable.transform("all")
    result.groupby(["ba_id", "local_day"]).agg(
        usable=("day_usable", "all"), hours=("usable", "size"), covered_hours=("usable", "sum")
    ).to_csv(out / "matched_support.csv")
    return result[result.day_usable].copy().reset_index(drop=True)


def asymmetric_loss(y, pred, under=5):
    error = np.asarray(y) - np.asarray(pred)
    return np.maximum(-error, 0) + under * np.maximum(error, 0)


def action_bank(fresh, cached, none, fresh_available=True, cached_available=True):
    """All policies receive exactly the same feasible candidate actions."""
    f = fresh if fresh_available else (cached if cached_available else none)
    c = cached if cached_available else none
    hedge = 0.5 * (c + none)
    values = np.stack([f, c, none, hedge])
    robust = (values.min(axis=0) + 5 * values.max(axis=0)) / 6
    return np.stack([f, c, none, hedge, robust])


def evidence_features(
    tf, tc, tg, bank, normalizer, fresh_available, cached_available, gfs_available, calendar
):
    available = fresh_available and cached_available
    feature = [
        np.mean(abs(tf - tg)) if fresh_available and gfs_available else 0,
        np.mean(abs(tc - tg)) if cached_available and gfs_available else 0,
        np.mean(abs(tf - tc)) if available else 0,
        np.mean(tf - tg) if fresh_available and gfs_available else 0,
        np.mean(tf - tc) if available else 0,
        np.sum(abs(bank[0] - bank[1])) / normalizer,
        np.sum(abs(bank[0] - bank[2])) / normalizer,
        float(fresh_available),
        float(cached_available),
        float(gfs_available),
        float(np.mean(tf)) if fresh_available else 0,
        float(np.mean(tc)) if cached_available else 0,
        *calendar,
    ]
    return np.asarray(feature, dtype=float)


def structured_actions(
    features, threshold_f, sensitivity, evidence_only=False, sensitivity_only=False
):
    frame = pd.DataFrame(features, columns=FEATURES)
    choice = np.zeros(len(frame), dtype=int)
    choice[~frame.fresh_available.astype(bool)] = 1
    choice[(frame.fresh_available == 0) & (frame.cached_available == 0)] = 2
    valid = (
        (frame.fresh_available == 1) & (frame.cached_available == 1) & (frame.gfs_available == 1)
    )
    evidence = frame.fresh_gfs_f - frame.cached_gfs_f > threshold_f
    sensitive = frame.decision_sensitivity > sensitivity
    condition = (
        sensitive if sensitivity_only else evidence if evidence_only else evidence & sensitive
    )
    choice[valid & condition] = 1
    # Persistent disagreement with both versions: hedge cached with weather-free.
    if not sensitivity_only:
        both = np.minimum(frame.fresh_gfs_f, frame.cached_gfs_f) > 3 * threshold_f
        choice[
            valid & both & (True if evidence_only else (frame.none_sensitivity > sensitivity))
        ] = 3
    return choice


def bootstrap(values, days, block_days, n_boot=2000, seed=20261204):
    """Resample nonoverlapping calendar blocks; all BAs stay jointly clustered."""
    frame = pd.DataFrame({"day": days, "value": values})
    dates = sorted(frame.day.unique())
    blocks, block = [], []
    previous = None
    for day in dates:
        stamp = pd.Timestamp(day)
        if block and (len(block) == block_days or stamp - previous != pd.Timedelta(days=1)):
            blocks.append(block)
            block = []
        block.append(day)
        previous = stamp
    if block:
        blocks.append(block)
    grouped = [
        (frame[frame.day.isin(b)].value.sum(), frame[frame.day.isin(b)].value.count())
        for b in blocks
    ]
    sums, counts = np.array(grouped).T
    indices = np.random.default_rng(seed).integers(0, len(blocks), size=(n_boot, len(blocks)))
    samples = sums[indices].sum(axis=1) / counts[indices].sum(axis=1)
    return {
        "mean": float(frame.value.mean()),
        "lo": float(np.quantile(samples, 0.025)),
        "hi": float(np.quantile(samples, 0.975)),
        "blocks": len(blocks),
    }


def policies(root, out, cfg):
    from safegrid.research_policy import require_simulation_authorization

    require_simulation_authorization()
    if (out / "policy_daily.parquet").exists():
        print("Policy outputs exist; preserved", flush=True)
        return
    start = time.time()
    frame = fixed_origin_weather(root, out, pd.read_parquet(out / "prepared.parquet"))
    cal = json.loads((out / "calibration.json").read_text())
    normalizers = cal["daily_load_2024"]
    art = joblib.load(root / "outputs/frozen_models/main/dfout_wfcst/local_lgbm/seed0/model.joblib")
    an = joblib.load(root / "outputs/frozen_models/main/dfout_wnone/local_lgbm/seed0/model.joblib")
    peak = frame.local_timestamp.dt.hour.between(12, 20).to_numpy()
    pred = {}
    print("Predicting weather perturbations on matched issuance support", len(frame), flush=True)
    for name in ["fresh", "cached"]:
        temp = frame.temp_clean if name == "fresh" else frame.temp_stale_6h
        for bias in [0, -4, -2, 2, 4, -0.5, 0.5, -1, 1, -1.5, 1.5]:
            pred[name, bias] = (
                weather_predict(art, frame, temp + peak * bias * 1.8)
                + frame.ba_id.map(cal["weather"]).to_numpy()
            )
    pred["none", 0] = predict_frozen(an, frame) + frame.ba_id.map(cal["none"]).to_numpy()
    # Product bias correction uses only selector-fit months, never October or 2025/26.
    fit = (frame.study_split == "development") & frame.local_timestamp.dt.month.isin(
        cfg["selector_fit_months"]
    )
    correction = (
        (frame.loc[fit, "temp_clean"] - frame.loc[fit, "temp_gfs"])
        .groupby(frame.loc[fit, "ba_id"])
        .median()
        .to_dict()
    )
    write_json(out / "gfs_bias_correction_2024_fit_only.json", correction)
    frame["gfs_adjusted"] = frame.temp_gfs + frame.ba_id.map(correction)
    features, bank_list, actuals, info, losses = [], [], [], [], []
    for (ba, day), group in frame.groupby(["ba_id", "local_day"], sort=True):
        ix = group.index.to_numpy()
        y = group.demand.to_numpy()
        none = pred["none", 0][ix]
        tf0, tc0, tg0 = (
            group.temp_clean.to_numpy(),
            group.temp_stale_6h.to_numpy(),
            group.gfs_adjusted.to_numpy(),
        )
        pk = group.local_timestamp.dt.hour.between(12, 20).to_numpy()
        for scenario in SCENARIOS:
            fb, cb, gb = 0, 0, 0
            fa, ca, ga = True, True, True
            if scenario.startswith("fresh_"):
                fb = {"neg2": -2, "pos2": 2, "neg4": -4, "pos4": 4}[scenario[6:]]
            elif scenario in ("persistent_neg2", "both_products_neg2"):
                fb, cb = -2, -2
                gb = -2 if scenario == "both_products_neg2" else 0
            elif scenario == "adaptive_direction":
                # Attacker chooses direction using forecasts alone, never actual y.
                fb = -2 if np.mean(pred["fresh", -2][ix]) < np.mean(pred["fresh", 2][ix]) else 2
            elif scenario in ("benign_missing", "withheld", "late", "rollback"):
                fa = False
            elif scenario == "gfs_outage":
                ga = False
            elif scenario == "all_weather_missing":
                fa, ca, ga = False, False, False
            bank = action_bank(pred["fresh", fb][ix], pred["cached", cb][ix], none, fa, ca)
            calendar = [
                group.month_sin.iloc[0],
                group.month_cos.iloc[0],
                group.is_weekend.iloc[0],
                group.demand_lag_168.mean() * 24 / normalizers[ba],
            ]
            x = evidence_features(
                tf0 + pk * fb * 1.8,
                tc0 + pk * cb * 1.8,
                tg0 + pk * gb * 1.8,
                bank,
                normalizers[ba],
                fa,
                ca,
                ga,
                calendar,
            )
            features.append(x)
            bank_list.append(bank)
            actuals.append(y)
            losses.append(asymmetric_loss(y[None, :], bank).sum(axis=1) / normalizers[ba] * 100)
            info.append(
                {
                    "ba_id": ba,
                    "local_day": day,
                    "scenario": scenario,
                    "study_split": group.study_split.iloc[0],
                    "attack_direction_c": fb,
                    "normalizer": normalizers[ba],
                }
            )
    X, banks, y, L = map(np.asarray, (features, bank_list, actuals, losses))
    meta = pd.DataFrame(info)
    dev = meta.study_split.eq("development").to_numpy()
    months = pd.to_datetime(meta.local_day).dt.month
    training = dev & months.isin(cfg["selector_fit_months"]).to_numpy()
    tuning = dev & months.isin(cfg["selector_tune_months"]).to_numpy()
    if not training.any() or not tuning.any():
        raise ValueError("Empty selector fitting/tuning split")
    tried, best, best_score = [], None, float("inf")
    for threshold in cfg["structured_gate_threshold_f"]:
        for sensitivity in cfg["structured_gate_sensitivity_daily_load_fraction"]:
            a = structured_actions(X[tuning], threshold, sensitivity)
            score = float(L[tuning][np.arange(tuning.sum()), a].mean())
            tried.append(
                {"threshold_f": threshold, "sensitivity": sensitivity, "tune_loss_pct": score}
            )
            if score < best_score:
                best, best_score = (threshold, sensitivity), score
    models, selector_times = [], []
    for leaf in cfg["selector_min_leaf"]:
        t = time.time()
        model = ExtraTreesRegressor(
            n_estimators=cfg["selector_trees"],
            min_samples_leaf=leaf,
            random_state=cfg["seed"],
            n_jobs=12,
            max_features=1.0,
        )
        model.fit(X[training], L[training])
        a = model.predict(X[tuning]).argmin(axis=1)
        score = float(L[tuning][np.arange(tuning.sum()), a].mean())
        models.append((score, leaf, model))
        selector_times.append(
            {"min_leaf": leaf, "tune_loss_pct": score, "train_seconds": time.time() - t}
        )
    _, leaf, selector = min(models, key=lambda t: (t[0], t[1]))
    joblib.dump(selector, out / "selector_2024_only.joblib")
    # Adaptive attackers know the frozen defense. Choose among bounded, coherent
    # temperature biases to minimize the *defended predicted schedule*, using no
    # realized demand. Both defenders face exactly the same selected payload.
    adaptive_x, adaptive_banks, adaptive_y, adaptive_loss, adaptive_info = [], [], [], [], []
    for (ba, day), group in frame[frame.study_split.eq("exposed_exploratory")].groupby(
        ["ba_id", "local_day"], sort=True
    ):
        ix = group.index.to_numpy()
        actual = group.demand.to_numpy()
        pk = group.local_timestamp.dt.hour.between(12, 20).to_numpy()
        calendar = [
            group.month_sin.iloc[0],
            group.month_cos.iloc[0],
            group.is_weekend.iloc[0],
            group.demand_lag_168.mean() * 24 / normalizers[ba],
        ]
        possibilities = []
        for bias in [-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2]:
            bank = action_bank(pred["fresh", bias][ix], pred["cached", 0][ix], pred["none", 0][ix])
            x = evidence_features(
                group.temp_clean.to_numpy() + pk * bias * 1.8,
                group.temp_stale_6h.to_numpy(),
                group.gfs_adjusted.to_numpy(),
                bank,
                normalizers[ba],
                True,
                True,
                True,
                calendar,
            )
            possibilities.append((bias, bank, x))
        candidate_x = np.stack([p[2] for p in possibilities])
        for target in ["gate", "selector"]:
            decisions = (
                structured_actions(candidate_x, *best)
                if target == "gate"
                else selector.predict(candidate_x).argmin(axis=1)
            )
            objectives = [p[1][decisions[j]].mean() for j, p in enumerate(possibilities)]
            selected = int(np.argmin(objectives))
            bias, bank, x = possibilities[selected]
            adaptive_x.append(x)
            adaptive_banks.append(bank)
            adaptive_y.append(actual)
            adaptive_loss.append(
                asymmetric_loss(actual[None, :], bank).sum(axis=1) / normalizers[ba] * 100
            )
            adaptive_info.append(
                {
                    "ba_id": ba,
                    "local_day": day,
                    "scenario": "policy_aware_" + target,
                    "study_split": "exposed_exploratory",
                    "attack_direction_c": bias,
                    "normalizer": normalizers[ba],
                }
            )
    X = np.concatenate([X, adaptive_x])
    banks = np.concatenate([banks, adaptive_banks])
    y = np.concatenate([y, adaptive_y])
    L = np.concatenate([L, adaptive_loss])
    info += adaptive_info
    meta = pd.DataFrame(info)
    chosen = {
        "always_fresh": np.zeros(len(meta), int),
        "always_cached": np.ones(len(meta), int),
        "always_no_weather": np.full(len(meta), 2),
        "receipt_fixed_fallback": np.where(X[:, 7] > 0, 0, np.where(X[:, 8] > 0, 1, 2)),
        "provenance_blind_robust": np.full(len(meta), 4),
        "equal_information_selector": selector.predict(X).argmin(axis=1),
        "coupled_gate": structured_actions(X, *best),
        "evidence_only_gate": structured_actions(X, *best, evidence_only=True),
        "sensitivity_only_gate": structured_actions(X, *best, sensitivity_only=True),
    }
    # Exact same observations must yield same decisions for missing vs withholding.
    for policy, choices in chosen.items():
        a = choices[meta.scenario.eq("benign_missing")]
        b = choices[meta.scenario.eq("withheld")]
        if not np.array_equal(a, b):
            raise AssertionError("Unobservable cause leaked into policy")
    rows = []
    for policy, choices in chosen.items():
        predictions = banks[np.arange(len(meta)), choices]
        error = y - predictions
        sf = (error > 0.05 * y.max(axis=1)[:, None]).sum(axis=1)
        for i, record in enumerate(info):
            if record["study_split"] != "exposed_exploratory":
                continue
            rows.append(
                {
                    **record,
                    "policy": policy,
                    "action": ACTIONS[choices[i]],
                    "loss_pct": L[i, choices[i]],
                    "sf5": int(sf[i]),
                    "mean_signed_error_mw": float(-error[i].mean()),
                    **{
                        f"loss_pct_c{c}": float(
                            asymmetric_loss(y[i], predictions[i], c).sum()
                            / record["normalizer"]
                            * 100
                        )
                        for c in [2, 10]
                    },
                }
            )
    result = pd.DataFrame(rows)
    result.to_parquet(out / "policy_daily.parquet", index=False)
    result.groupby(["scenario", "policy"]).agg(
        days=("loss_pct", "size"),
        mean_loss_pct=("loss_pct", "mean"),
        median_loss_pct=("loss_pct", "median"),
        p95_loss_pct=("loss_pct", lambda v: v.quantile(0.95)),
        sf5_hours_per100days=("sf5", lambda v: v.mean() * 100),
    ).to_csv(out / "policy_summary.csv")
    result.groupby(["scenario", "policy", "ba_id"]).agg(
        days=("loss_pct", "size"),
        mean_loss_pct=("loss_pct", "mean"),
        sf5_per100days=("sf5", lambda v: v.mean() * 100),
    ).to_csv(out / "policy_by_ba.csv")
    # Reusable prediction artifacts contain all policies' identical action bank.
    np.savez_compressed(
        out / "action_bank.npz",
        banks=banks,
        actuals=y,
        features=X,
        losses=L,
        **{f"policy_{name}": values for name, values in chosen.items()},
    )
    meta.to_parquet(out / "action_bank_index.parquet", index=False)
    frame.to_parquet(out / "matched_hourly_inputs.parquet", index=False)
    frozen = {
        "trained_on": "2024 Jan/Apr/Jul windows",
        "tuned_on": "2024 October window",
        "feature_allow_list": FEATURES,
        "selected_gate": {"threshold_f": best[0], "sensitivity": best[1]},
        "selected_selector_min_leaf": leaf,
        "gate_candidates": tried,
        "selector_candidates": selector_times,
        "policy_seconds": time.time() - start,
        "training_examples": int(training.sum()),
        "tuning_examples": int(tuning.sum()),
        "scenario_prior": (
            "uniform synthetic cells for development only; not measured real attack probability"
        ),
        "adaptive_attacker": (
            "nine coherent peak-hour biases within +/-2C, full frozen-defense knowledge, "
            "minimize defended predicted mean load without actual demand"
        ),
        "c2_c10_sensitivity": (
            "frozen c5 forecasts and actions; alternative penalties only; "
            "NOT separately recalibrated"
        ),
    }
    write_json(out / "policy_freeze.json", frozen)
    write_json(
        out / "receipt_control_results.json",
        {
            "mode": "synthetic replay with real Ed25519 checks",
            "historical_receipt_status": "UNKNOWN",
            "tests": receipt_experiment(),
        },
    )
    comparisons = []
    for scenario, group in result.groupby("scenario"):
        pivot = group.pivot(index=["ba_id", "local_day"], columns="policy", values="loss_pct")
        for baseline in [
            "always_cached",
            "receipt_fixed_fallback",
            "provenance_blind_robust",
            "equal_information_selector",
            "evidence_only_gate",
        ]:
            delta = pivot.coupled_gate - pivot[baseline]
            for block in cfg["bootstrap"]["block_days"]:
                comparisons.append(
                    {
                        "scenario": scenario,
                        "baseline": baseline,
                        "block_days": block,
                        **bootstrap(
                            delta.values,
                            pivot.index.get_level_values("local_day"),
                            block,
                            cfg["bootstrap"]["replicates"],
                        ),
                        "harm_share": float((delta > 0).mean()),
                        "benefit_share": float((delta < 0).mean()),
                    }
                )
    pd.DataFrame(comparisons).to_csv(out / "paired_policy_effects.csv", index=False)
    print(
        "Policies completed",
        len(result),
        "records in",
        round(time.time() - start, 1),
        "s",
        flush=True,
    )
    print(
        result[result.scenario.isin(["clean", "fresh_neg2", "persistent_neg2"])]
        .groupby(["scenario", "policy"])
        .loss_pct.mean()
        .to_string(),
        flush=True,
    )


def run_phase(phase, root, out, cfg, workers):
    from safegrid.research_policy import require_simulation_authorization

    require_simulation_authorization()
    if phase == "policies":
        policies(root, out, cfg)
    elif phase == "uc":
        from safegrid.pilot.scheduling_control import run_scheduling

        run_scheduling(root, out, cfg, workers)
    elif phase == "report":
        from safegrid.pilot.dissertation_report import build_report

        build_report(root, out, cfg)
