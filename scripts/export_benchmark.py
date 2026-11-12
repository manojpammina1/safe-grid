"""Build a deterministic private benchmark candidate; never publish or upload."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from safegrid.benchmark.export import (
    checksum_manifest,
    cold_normalization,
    full_normalization,
    released_data,
    released_origins,
    write_json,
    write_parquet,
)
from safegrid.data.eia930_bulk import read_balance_csv
from safegrid.data.eia930_v5 import calendar_features, utc_calendar
from safegrid.data.holdout import require_holdout_authorization
from safegrid.evaluation.df_quality import forecast_quality_flags
from safegrid.evaluation.frozen_models import file_sha256, verify_registered_inputs
from safegrid.evaluation.leakage import per_ba_metrics

ROOT = Path(__file__).resolve().parents[1]
SPLITS = {"train": "train", "val": "val", "h1_2025": "H1", "h2_2026": "H2"}
METRICS = ["nmae", "mae", "mase", "daily_peak_mae", "peak_timing_error_h", "n"]
THIN = ["ba_id", "target_utc", "origin_utc", "yhat"]


class Release:
    def __init__(self, destination, development_only=False):
        self.out = destination.resolve()
        self.prereg = ROOT / "configs/prereg_b.yaml"
        self.protocol = yaml.safe_load(self.prereg.read_text())
        self.digest = file_sha256(self.prereg)
        self.development_only = development_only
        if not development_only:
            require_holdout_authorization(
                "H2",
                prereg=self.prereg,
                freeze=ROOT / "configs/freeze_b.json",
                h1_receipt=ROOT / "outputs/holdout/H1/completion.json",
            )
            for split in ["H1", "H2"]:
                receipt = json.loads(
                    (ROOT / f"outputs/holdout/{split}/completion.json").read_text()
                )
                if receipt["status"] != "complete" or receipt["prereg_sha256"] != self.digest:
                    raise PermissionError(
                        "Benchmark export requires verified completion of both scoring years"
                    )
        verify_registered_inputs(ROOT, self.protocol)
        if self.out.exists():
            raise FileExistsError("Retain existing candidates and export to an unused directory")
        self.out.mkdir(parents=True)
        self.registry = []
        self.schema = {
            "name": "SAFE-GRID-DA20 (working name; author approval pending)",
            "version": "draft-1",
            "private_candidate": True,
            "prereg_sha256": self.digest,
            "scope": "validation prototype only"
            if development_only
            else "completed registered validation/H1/H2",
            "normalization": "stats/full_normalization.json",
            "splits": {},
            "timezones": self.protocol["reporting_timezones"],
            "cold_start": {
                "history_days": self.protocol["cold_start"]["k_days"],
                "window_days": self.protocol["cold_start"]["window_local_days"],
                "primary_cell": self.protocol["cold_start"]["primary_cell"],
                "onboarding": {},
            },
            "feature_tiers": self.protocol["leakage"]["cells"],
            "task": self.protocol["task"],
            "claim_limits": self.protocol["claim_limits"],
            "code_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
        }

    def relative(self, path):
        return path.relative_to(self.out).as_posix()

    def sources(self):
        if self.development_only:
            calendar = pd.read_parquet(ROOT / "data/processed/eia930_v5_t0_development.parquet")
        else:
            calendar = pd.read_parquet(ROOT / "outputs/holdout/H2/data/calendar.parquet")
        observed = [
            pd.read_parquet(
                ROOT / "data/processed/eia930_v5_weather_approved.parquet",
                columns=["ba_id", "timestamp", "temp_f"],
            )
        ]
        forecasts = [pd.read_parquet(ROOT / "data/processed/eia930_v5_hrrr_forecasts.parquet")]
        if not self.development_only:
            for split in ["H1", "H2"]:
                folder = ROOT / f"outputs/holdout/{split}/data"
                observed.append(pd.read_parquet(folder / "observed_weather.parquet"))
                forecasts.append(pd.read_parquet(folder / "hrrr.parquet"))
        self.calendar = calendar
        self.raw_by_ba = {ba: group for ba, group in calendar.groupby("ba_id")}
        return released_data(
            calendar,
            pd.concat(observed, ignore_index=True),
            pd.concat(forecasts, ignore_index=True),
            self.protocol,
        )

    def cohort(self, raw_split, primary=False):
        if raw_split in {"train", "val"}:
            path = (
                ROOT / "outputs/leakage_primary_sensitivity/cohort/dfout_wfcst.parquet"
                if primary
                else ROOT / "outputs/leakage/cohort/dfin_wobs.parquet"
            )
        else:
            folder = ROOT / f"outputs/holdout/{raw_split}/leakage/cohort"
            path = folder / ("primary_coverage.parquet" if primary else "dfin_wobs.parquet")
        return pd.read_parquet(path)

    def warmup(self):
        raw = read_balance_csv(
            ROOT / "data/raw/eia930/zenodo-23856424/eia930-2022half1.zip", self.protocol["bas"]
        )
        raw["demand"] = raw.demand.where(raw.demand.gt(0))
        parts = []
        for ba, zone in self.protocol["reporting_timezones"].items():
            frame = calendar_features(
                raw.loc[raw.ba_id == ba],
                utc_calendar("2022-01-01", "2022-01-07", zone),
                zone,
                publication_lag_hours=1,
            ).reset_index()
            parts.append(frame.assign(ba_id=ba)[["ba_id", "timestamp", "demand"]])
        write_parquet(
            self.out / "data/warmup.parquet",
            pd.concat(parts, ignore_index=True).rename(
                columns={"timestamp": "target_utc", "demand": "demand_mw"}
            ),
        )
        self.schema["warmup_data"] = "data/warmup.parquet"

    def data_and_indexes(self):
        data = self.sources()
        flags = forecast_quality_flags(self.calendar, self.protocol["reporting_timezones"])
        flagged = set(zip(flags.loc[flags.flagged, "ba_id"], flags.loc[flags.flagged, "day"]))
        write_parquet(self.out / "origins/origins.parquet", released_origins(data))
        norms = {}
        for primary in [False, True]:
            key = "primary" if primary else "common"
            norms[key] = full_normalization(
                self.cohort("train", primary), self.protocol["reporting_timezones"]
            )
        write_json(self.out / self.schema["normalization"], norms)
        for name, raw_split in SPLITS.items():
            if self.development_only and raw_split in {"H1", "H2"}:
                continue
            part = data.loc[data.split == raw_split].copy()
            data_path = self.out / f"data/{name}.parquet"
            write_parquet(data_path, part)
            spec = {"data": self.relative(data_path), "indexes": {}, "local_reference": {}}
            for primary in [False, True]:
                key = "primary" if primary else "common"
                frame = self.cohort(raw_split, primary)
                selected = frame.loc[frame.split == raw_split]
                index = (
                    selected[["ba_id", "timestamp", "forecast_origin_utc"]]
                    .rename(
                        columns={"timestamp": "target_utc", "forecast_origin_utc": "origin_utc"}
                    )
                    .copy()
                )
                index["quality_flag"] = False
                for ba, group in index.groupby("ba_id"):
                    days = group.target_utc.dt.tz_convert(
                        self.protocol["reporting_timezones"][ba]
                    ).dt.strftime("%Y-%m-%d")
                    index.loc[group.index, "quality_flag"] = [(ba, day) in flagged for day in days]
                path = self.out / f"indexes/{name}_{key}.parquet"
                write_parquet(path, index.reset_index(drop=True))
                spec["indexes"][key] = self.relative(path)
            self.schema["splits"][name] = spec
        self.warmup()

    def full_history(self, name, raw_split):
        original = raw_split == "val"
        source = ROOT / (
            "outputs/leakage" if original else f"outputs/holdout/{raw_split}/leakage/main"
        )
        primary = ROOT / (
            "outputs/leakage_primary_sensitivity"
            if original
            else f"outputs/holdout/{raw_split}/leakage/primary_coverage"
        )
        for cohort, base, cells in [
            ("common", source, list(self.protocol["leakage"]["cells"])),
            ("primary", primary, ["dfout_wfcst"]),
        ]:
            references = {}
            for cell in cells:
                arms = [*self.protocol["leakage"]["arms"], "seasonal_naive"]
                if cohort == "common":
                    arms.append("eia_df")
                for arm in arms:
                    frames, expected = [], []
                    for seed in range(
                        5 if arm in {"local", "centralized", "fedavg", "ditto"} else 1
                    ):
                        folder = base / cell / arm / f"seed{seed}"
                        frames.append(
                            pd.read_parquet(folder / "predictions.parquet", columns=THIN).assign(
                                seed=seed
                            )
                        )
                        stats = json.loads((folder / "metrics_per_ba.json").read_text())["per_ba"]
                        expected.extend({"ba_id": ba, "seed": seed, **v} for ba, v in stats.items())
                    path = self.out / f"baselines/{name}/{cohort}/{cell}/{arm}.parquet"
                    write_parquet(path, pd.concat(frames, ignore_index=True))
                    expected = pd.DataFrame(expected).groupby("ba_id")[METRICS].mean().reset_index()
                    expected_path = path.with_suffix(".expected.csv")
                    expected.to_csv(expected_path, index=False, lineterminator="\n")
                    self.registry.append(
                        {
                            "path": self.relative(path),
                            "task": "full",
                            "split": name,
                            "cohort": cohort,
                            "cell": cell,
                            "arm": arm,
                            "expected": self.relative(expected_path),
                        }
                    )
                    if arm == "local_lgbm":
                        ref = expected[["ba_id", "nmae"]].copy()
                        if cohort == "common":
                            table = (
                                ROOT / "outputs/leakage/tables/per_ba.csv"
                                if original
                                else ROOT / f"outputs/holdout/{raw_split}/leakage/tables/per_ba.csv"
                            )
                            screened = pd.read_csv(table)
                            screened = (
                                screened[
                                    (screened.cell == cell)
                                    & (screened.arm == arm)
                                    & (screened.screen == "quality_screened")
                                ]
                                .set_index("ba_id")
                                .nmae
                            )
                            ref["nmae_screened"] = ref.ba_id.map(screened)
                        refpath = self.out / f"references/{name}_{cohort}_{cell}_local_lgbm.csv"
                        refpath.parent.mkdir(parents=True, exist_ok=True)
                        ref.to_csv(refpath, index=False, lineterminator="\n")
                        references[cell] = self.relative(refpath)
            self.schema["splits"][name]["local_reference"][cohort] = references

    def cold_start(self, name, raw_split):
        cold = self.protocol["cold_start"]
        folder = (
            ROOT / "outputs/cold_start/val"
            if raw_split == "val"
            else ROOT / f"outputs/holdout/{raw_split}/cold_start/{raw_split}"
        )
        dates = cold["validation_onboarding" if raw_split == "val" else f"{raw_split}_onboarding"]
        self.schema["cold_start"]["onboarding"][name] = dates
        common = (
            pd.read_parquet(ROOT / "outputs/leakage/cohort/dfout_wfcst.parquet")
            if raw_split == "val"
            else pd.read_parquet(
                ROOT / f"outputs/holdout/{raw_split}/leakage/cohort/cold_start.parquet"
            )
        )
        common = {ba: group for ba, group in common.groupby("ba_id")}
        normals = []
        for ba in cold["target_bas"]:
            for date in dates:
                for k in cold["k_days"]:
                    normals.append(
                        cold_normalization(
                            self.raw_by_ba[ba],
                            common[ba],
                            ba,
                            date,
                            k,
                            self.protocol["reporting_timezones"][ba],
                        )
                    )
        normpath = self.out / f"stats/{name}_cold_normalization.parquet"
        normframe = pd.DataFrame(normals)
        write_parquet(normpath, normframe)
        self.schema["splits"][name]["cold_normalization"] = self.relative(normpath)
        lookup = normframe.set_index(["ba_id", "k", "onboarding"])
        parts, expected = {}, {}
        for ba in cold["target_bas"]:
            for date in dates:
                for seed in cold["seeds"]:
                    root = folder / ba / date / f"seed{seed}"
                    metrics = json.loads((root / "metrics.json").read_text())["metrics"]
                    for row in metrics:
                        ref = lookup.loc[(ba, row["k"], date)]
                        if not np.isclose(
                            row["normalization"], ref.mean_history_load, rtol=0, atol=1e-9
                        ):
                            raise ValueError(
                                "Cold-start raw-history normalization did not reproduce"
                            )
                        if row["fitted_target_rows"] != ref.fitted_target_rows:
                            raise ValueError("Cold-start fitting-row count did not reproduce")
                        if not np.isclose(
                            row["mase"],
                            row["mae"] / ref.seasonal_history_mae,
                            rtol=1e-12,
                            atol=1e-12,
                        ):
                            raise ValueError("Cold-start training seasonal scale did not reproduce")
                        arm = row["arm"]
                        path = root / f"k{row['k']}" / arm / row["variant"] / "predictions.parquet"
                        frame = pd.read_parquet(path, columns=THIN).assign(
                            seed=seed, k=row["k"], onboarding=date
                        )
                        parts.setdefault(arm, []).append(frame)
                        expected.setdefault(arm, []).append(
                            {
                                key: row[key]
                                for key in ["ba_id", "k", "onboarding", "seed", *METRICS]
                            }
                        )
                    # Registered secondary control: fixed 50/50 local + pooled.
                    # It has no fitting step and does not replace a primary arm.
                    derived_root = (
                        ROOT / "outputs/scoring_analysis_reproduction_20261111/cold_start"
                        if raw_split == "val"
                        else folder
                    )
                    for k in cold["k_days"]:
                        path = (
                            derived_root
                            / "controls"
                            / ba
                            / date
                            / f"seed{seed}"
                            / f"k{k}/local_pooled_predictions.parquet"
                        )
                        frame = pd.read_parquet(path)
                        ref = lookup.loc[(ba, k, date)]
                        values = per_ba_metrics(
                            frame,
                            {ba: ref.mean_history_load},
                            self.protocol["reporting_timezones"],
                            {ba: ref.seasonal_history_mae},
                        )[ba]
                        arm = "avg_local_pool"
                        parts.setdefault(arm, []).append(
                            frame[THIN].assign(seed=seed, k=k, onboarding=date)
                        )
                        expected.setdefault(arm, []).append(
                            {"ba_id": ba, "k": k, "onboarding": date, "seed": seed, **values}
                        )
        for arm, frames in parts.items():
            path = self.out / f"baselines/{name}/cold_start/{arm}.parquet"
            write_parquet(path, pd.concat(frames, ignore_index=True))
            frame = pd.DataFrame(expected[arm])
            detailed = path.with_suffix(".fold_metrics.csv")
            frame.to_csv(detailed, index=False, lineterminator="\n")
            grouped = frame.groupby(["ba_id", "k"])[METRICS].mean().reset_index()
            expected_path = path.with_suffix(".expected.csv")
            grouped.to_csv(expected_path, index=False, lineterminator="\n")
            self.registry.append(
                {
                    "path": self.relative(path),
                    "task": "cold",
                    "split": name,
                    "arm": arm,
                    "cohort": "common",
                    "cell": cold["primary_cell"],
                    "expected": self.relative(expected_path),
                    "fold_metrics": self.relative(detailed),
                }
            )
            if arm == "local_lgbm":
                self.schema["splits"][name]["cold_local_reference"] = self.relative(detailed)

    def finish(self):
        shutil.copy2(self.prereg, self.out / "preregistration.yaml")
        shutil.copy2(ROOT / "configs/freeze_b.json", self.out / "author_freeze.json")
        for path in (ROOT / "benchmark/scorer").rglob("*"):
            if (
                path.is_file()
                and (path.suffix in {".py", ".md"} or path.name == "pyproject.toml")
                and "__pycache__" not in path.parts
            ):
                dest = self.out / "scorer" / path.relative_to(ROOT / "benchmark/scorer")
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, dest)
        shutil.copy2(ROOT / "LICENSE", self.out / "scorer/LICENSE")
        for path in (ROOT / "benchmark/release_docs").glob("*"):
            if path.is_file():
                shutil.copy2(path, self.out / path.name)
        self.evidence()
        if not self.development_only:
            shutil.copy2(
                self.out / "baselines/h1_2025/common/dfout_wfcst/local_lgbm.parquet",
                self.out / "baselines/local_lgbm_h1.parquet",
            )
        write_json(self.out / "baselines/registry.json", self.registry)
        with (self.out / "protocol.yaml").open("w", encoding="utf-8", newline="\n") as handle:
            yaml.safe_dump(self.schema, handle, sort_keys=False, width=98)
        write_json(
            self.out / "RELEASE_STATUS.json",
            {
                "public": False,
                "doi": "UNKNOWN: not reserved",
                "authors": "UNKNOWN: author-approved final list required",
                "name": "Working name, author decision pending",
                "release_licence_signoff": "PENDING",
                "repo_owner_consent": "PENDING",
                "source_archive_doi": "10.5281/zenodo.23856424 (input archive, not this benchmark)",
            },
        )
        return checksum_manifest(self.out)

    def evidence(self):
        """Retain analysis tables, source cards and access receipts with the candidate."""

        def copy(source, relative):
            if not source.is_file():
                raise FileNotFoundError(f"Required benchmark evidence missing: {source}")
            target = self.out / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)

        for name, raw_split in SPLITS.items():
            if raw_split == "train" or (self.development_only and raw_split in {"H1", "H2"}):
                continue
            original = raw_split == "val"
            leakage = ROOT / (
                "outputs/leakage/tables"
                if original
                else f"outputs/holdout/{raw_split}/leakage/tables"
            )
            cold = ROOT / (
                "outputs/cold_start/val"
                if original
                else f"outputs/holdout/{raw_split}/cold_start/{raw_split}"
            )
            for path in sorted(leakage.glob("*.csv")):
                copy(path, f"analysis/{name}/leakage/{path.name}")
            for path in sorted(cold.glob("*.csv")):
                copy(path, f"analysis/{name}/cold_start/{path.name}")
            if not original:
                for receipt in [
                    "completion.json",
                    "verification.json",
                    "data/target_access.json",
                    "data/calendar_receipt.json",
                    "data/hrrr_coverage.json",
                    "data/observed_weather_coverage.json",
                ]:
                    copy(
                        ROOT / f"outputs/holdout/{raw_split}" / receipt,
                        f"evidence/{name}/{receipt}",
                    )
        for name in ["DATASET_CARD_eia930_v1.md", "DATASET_CARD_hrrr.md", "SCORING_WEATHER_FIX.md"]:
            copy(ROOT / "docs" / name, f"evidence/{name}")
        copy(ROOT / "data/raw/hrrr/availability_2024_2026.csv", "evidence/hrrr_availability.csv")
        copy(
            ROOT / "data/raw/eia930/zenodo-23856424/verified_metadata_20261111.json",
            "evidence/input_archive_metadata.json",
        )
        write_json(self.out / "evidence/approved_stations.json", self.protocol["stations"])
        for name in ["claims_final.md", "novelty_matrix.md"]:
            copy(ROOT / "lit_review" / name, f"evidence/literature/{name}")


def main(args):
    release = Release(args.output, args.development_only)
    release.data_and_indexes()
    for name, raw_split in SPLITS.items():
        if raw_split == "train" or (args.development_only and raw_split in {"H1", "H2"}):
            continue
        release.full_history(name, raw_split)
        release.cold_start(name, raw_split)
    checksums = release.finish()
    print(
        json.dumps(
            {
                "candidate": str(release.out),
                "files": len(checksums),
                "baseline_entries": len(release.registry),
                "published": False,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--development-only", action="store_true")
    main(parser.parse_args())
