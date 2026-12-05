"""Independent coverage validation and benchmark metric calculation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

RATIO_TIE_TOLERANCE = 1e-12


def error_harm_share(ratios, threshold):
    """Do not classify CSV round-trip noise at a comparison threshold as harm."""
    return float((ratios > threshold + RATIO_TIE_TOLERANCE).mean())


def utc_column(values, name):
    if isinstance(values.dtype, pd.DatetimeTZDtype):
        parsed = values.dt.tz_convert("UTC")
    elif values.dtype == object or isinstance(values.dtype, pd.StringDtype):
        if not values.astype(str).str.contains(r"(?:Z|[+-]\d{2}:\d{2})$", regex=True).all():
            raise ValueError(f"{name} must include an explicit UTC offset")
        parsed = pd.to_datetime(values, utc=True, errors="coerce")
    else:
        raise ValueError(f"{name} must be timezone-aware")
    if parsed.isna().any():
        raise ValueError(f"{name} contains invalid timestamps")
    return parsed


def validate_predictions(predictions, expected, group_keys=()):
    needed = [*group_keys, "ba_id", "target_utc", "origin_utc", "yhat"]
    missing = set(needed) - set(predictions)
    if missing:
        raise ValueError(f"Missing prediction columns: {sorted(missing)}")
    result = predictions.copy()
    if result.empty or result.ba_id.isna().any():
        raise ValueError("Predictions require nonempty BA coverage")
    for name in ["target_utc", "origin_utc"]:
        result[name] = utc_column(result[name], name)
    result["yhat"] = pd.to_numeric(result.yhat, errors="coerce")
    if not np.isfinite(result.yhat).all():
        raise ValueError("Predictions contain nonfinite yhat values")
    if "seed" not in result:
        result["seed"] = 0
    numeric = pd.to_numeric(result.seed, errors="coerce")
    if numeric.isna().any() or (numeric < 0).any() or (numeric % 1 != 0).any():
        raise ValueError("Seeds must be nonnegative integers")
    result["seed"] = numeric.astype("int64")
    keys = [*group_keys, "ba_id", "target_utc", "origin_utc"]
    if result.duplicated(["seed", *group_keys, "ba_id", "target_utc"]).any():
        raise ValueError("Duplicate prediction keys within a seed")
    for seed, rows in result.groupby("seed"):
        actual = pd.MultiIndex.from_frame(rows[keys])
        wanted = pd.MultiIndex.from_frame(expected[keys])
        absent, extra = wanted.difference(actual), actual.difference(wanted)
        if len(absent) or len(extra):
            raise ValueError(
                f"Seed {seed}: {len(absent)} missing and {len(extra)} unexpected rows/origins"
            )
    # Supplied labels and references are never trusted as scoring truth.
    result = result[[*keys, "seed", "yhat"]]
    return (
        result.merge(expected, on=keys, how="left", validate="many_to_one")
        .sort_values([*group_keys, "seed", "ba_id", "target_utc"])
        .reset_index(drop=True)
    )


def metric_row(rows, mean, seasonal_mae, zone):
    if not np.isfinite(mean) or mean <= 0:
        raise ValueError("Invalid registered load-normalization denominator")
    y, prediction = rows.demand_mw.to_numpy(), rows.yhat.to_numpy()
    if not np.isfinite(y).all():
        raise ValueError("Scoring index contains unavailable target values")
    mae = float(np.abs(y - prediction).mean())
    days = rows.target_utc.dt.tz_convert(zone).dt.date
    work = rows.assign(day=days)
    daily = work.groupby("day", sort=True)
    maximum = daily[["demand_mw", "yhat"]].max()
    actual = work.loc[daily.demand_mw.idxmax(), "target_utc"].reset_index(drop=True)
    predicted = work.loc[daily.yhat.idxmax(), "target_utc"].reset_index(drop=True)
    return {
        "nmae": mae / mean,
        "mae": mae,
        "mase": mae / seasonal_mae if seasonal_mae > 0 else None,
        "daily_peak_mae": float((maximum.demand_mw - maximum.yhat).abs().mean()),
        "peak_timing_error_h": float((actual - predicted).abs().dt.total_seconds().mean() / 3600),
        "n": len(rows),
    }


class Benchmark:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.protocol = yaml.safe_load((self.root / "protocol.yaml").read_text(encoding="utf-8"))

    def path(self, value):
        path = (self.root / value).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Benchmark metadata path leaves the release directory")
        return path

    def expected(self, split, cohort):
        spec = self.protocol["splits"][split]
        index = pd.read_parquet(self.path(spec["indexes"][cohort]))
        truth = pd.read_parquet(
            self.path(spec["data"]), columns=["ba_id", "target_utc", "demand_mw"]
        )
        result = index.merge(truth, on=["ba_id", "target_utc"], how="left", validate="one_to_one")
        for name in ["target_utc", "origin_utc"]:
            result[name] = utc_column(result[name], name)
        return result

    def full_history(
        self, predictions, split, cohort="common", quality_screen=False, cell="dfout_wfcst"
    ):
        rows = validate_predictions(predictions, self.expected(split, cohort))
        if quality_screen:
            rows = rows.loc[~rows.quality_flag]
        norms = json.loads(self.path(self.protocol["normalization"]).read_text())[cohort]
        records = []
        for (seed, ba), group in rows.groupby(["seed", "ba_id"]):
            ref = norms[ba]
            records.append(
                {
                    "seed": int(seed),
                    "ba_id": ba,
                    **metric_row(
                        group,
                        ref["mean_training_load"],
                        ref["seasonal_training_mae"],
                        ref["timezone"],
                    ),
                }
            )
        detailed = pd.DataFrame(records)
        detailed["mase"] = pd.to_numeric(detailed.mase, errors="coerce")
        if detailed.ba_id.nunique() != len(norms):
            raise ValueError("The requested screen removed every row of a registered BA")
        metrics = ["nmae", "mae", "mase", "daily_peak_mae", "peak_timing_error_h", "n"]
        per_ba = detailed.groupby("ba_id")[metrics].mean().reset_index()
        summary = {
            "split": split,
            "cohort": cohort,
            "cell": cell,
            "quality_screened": quality_screen,
            "seeds": int(rows.seed.nunique()),
            "n_bas": len(per_ba),
            "aggregation": "mean metric across seeds within BA, then BA median",
            "numerical_ratio_tie_tolerance": RATIO_TIE_TOLERANCE,
        }
        for metric in metrics:
            if metric != "n":
                valid = per_ba[metric].dropna()
                summary[f"median_{metric}"] = float(valid.median()) if len(valid) else None
        reference = self.protocol["splits"][split].get("local_reference", {}).get(cohort)
        if isinstance(reference, dict):
            if cell not in reference:
                raise ValueError("No registered local-LightGBM comparison exists for this cell")
            reference = reference[cell]
        if reference:
            baseline = pd.read_csv(self.path(reference)).set_index("ba_id")
            key = "nmae_screened" if quality_screen else "nmae"
            ratio = per_ba.set_index("ba_id").nmae / baseline[key]
            if ratio.isna().any():
                raise ValueError("Local-LightGBM baseline coverage mismatch")
            summary.update(
                harm_share_vs_local_lgbm=error_harm_share(ratio, 1),
                harm_share_gt2pct_vs_local_lgbm=error_harm_share(ratio, 1.02),
            )
        return detailed, per_ba, summary

    def cold_expected(self, split, histories=None):
        base = self.expected(split, "common")
        cold = self.protocol["cold_start"]
        histories = cold["history_days"] if histories is None else histories
        if not set(histories).issubset(cold["history_days"]) or not histories:
            raise ValueError("Requested target histories are not in the released protocol")
        pieces = []
        for date in cold["onboarding"][split]:
            local = pd.Timestamp(date)
            for ba, zone in self.protocol["timezones"].items():
                first = local.tz_localize(zone).tz_convert("UTC")
                stop = (
                    (local + pd.Timedelta(days=cold["window_days"]))
                    .tz_localize(zone)
                    .tz_convert("UTC")
                )
                window = base.loc[
                    (base.ba_id == ba) & base.target_utc.ge(first) & base.target_utc.lt(stop)
                ]
                if window.empty:
                    raise ValueError(f"Registered cold-start window is empty: {ba}/{date}")
                pieces.extend(window.assign(k=k, onboarding=date) for k in histories)
        expected = pd.concat(pieces, ignore_index=True)
        norms = pd.read_parquet(self.path(self.protocol["splits"][split]["cold_normalization"]))
        expected = expected.merge(
            norms, on=["ba_id", "k", "onboarding"], how="left", validate="many_to_one"
        )
        if expected[["mean_history_load", "seasonal_history_mae"]].isna().any().any():
            raise ValueError("Released cold-start normalization is incomplete")
        return expected

    def cold_start(self, predictions, split, histories=None):
        expected = self.cold_expected(split, histories)
        rows = validate_predictions(predictions, expected, group_keys=["k", "onboarding"])
        records = []
        for (seed, ba, k, date), group in rows.groupby(["seed", "ba_id", "k", "onboarding"]):
            ref = group.iloc[0]
            records.append(
                {
                    "seed": int(seed),
                    "ba_id": ba,
                    "k": int(k),
                    "onboarding": date,
                    **metric_row(
                        group,
                        ref.mean_history_load,
                        ref.seasonal_history_mae,
                        self.protocol["timezones"][ba],
                    ),
                }
            )
        detailed = pd.DataFrame(records)
        detailed["mase"] = pd.to_numeric(detailed.mase, errors="coerce")
        metrics = ["nmae", "mae", "mase", "daily_peak_mae", "peak_timing_error_h", "n"]
        per_ba = detailed.groupby(["ba_id", "k"])[metrics].mean().reset_index()
        reference = self.protocol["splits"][split].get("cold_local_reference")
        if reference:
            baseline = (
                pd.read_csv(self.path(reference)).groupby(["ba_id", "k", "onboarding"]).nmae.mean()
            )
            model = detailed.groupby(["ba_id", "k", "onboarding"]).nmae.mean()
            ratio = model / baseline.reindex(model.index)
            if not np.isfinite(ratio).all():
                raise ValueError("Cold-start local-LightGBM reference is missing or undefined")
            ratio = ratio.groupby(level=["ba_id", "k"]).mean().rename("error_ratio_vs_local_lgbm")
            per_ba = per_ba.merge(ratio.reset_index(), on=["ba_id", "k"], validate="one_to_one")
        summaries = []
        for k, group in per_ba.groupby("k"):
            summary = {"k": int(k), "n_bas": len(group)}
            for metric in metrics:
                if metric != "n":
                    valid = group[metric].dropna()
                    summary[f"median_{metric}"] = float(valid.median()) if len(valid) else None
            if reference:
                summary.update(
                    harm_share_vs_local_lgbm=error_harm_share(group.error_ratio_vs_local_lgbm, 1),
                    harm_share_gt2pct_vs_local_lgbm=error_harm_share(
                        group.error_ratio_vs_local_lgbm, 1.02
                    ),
                )
            summaries.append(summary)
        summary = {
            "task": "cold_start",
            "split": split,
            "seeds": int(rows.seed.nunique()),
            "numerical_ratio_tie_tolerance": RATIO_TIE_TOLERANCE,
            "aggregation": (
                "Mean seed metrics within BA/date; paired error ratios before averaging dates; "
                "BA medians within k"
            ),
            "histories": summaries,
        }
        return detailed, per_ba, summary
