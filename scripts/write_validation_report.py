"""Assemble the author report from completed validation outputs, without fitting."""

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from safegrid.config.leakage_protocol import ARMS, CELLS

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads((ROOT / path).read_text())


def link(path, label=None):
    manifest = ROOT / "reports/validation_b/SOURCE_MANIFEST.json"
    mapping = (
        {row["source"]: row["path"] for row in json.loads(manifest.read_text())["files"]}
        if manifest.exists()
        else {}
    )
    destination = ROOT / mapping.get(Path(path).as_posix(), path)
    return f"[{label or Path(path).name}](<{destination.as_posix()}>)"


def table(frame, *, decimals=4):
    if frame.index.name or not isinstance(frame.index, pd.RangeIndex):
        frame = frame.reset_index().rename(columns={"index": "BA"})
    rows = [[str(column) for column in frame.columns]]
    for row in frame.itertuples(index=False, name=None):
        rows.append(
            [
                (f"{value:.3g}" if 0 < abs(value) < 10 ** (-decimals) else f"{value:.{decimals}f}")
                if isinstance(value, float)
                else str(value)
                for value in row
            ]
        )
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
    lines.extend("| " + " | ".join(row) + " |" for row in rows[1:])
    return "\n".join(lines) + "\n"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def budget_summary(path):
    data = pd.read_csv(path).query("cell == 'dfout_wfcst'")
    rows = []
    for arm, part in data.groupby("arm"):
        values = []
        for raw in part["selected"]:
            if not pd.isna(raw):
                value = json.loads(raw)
                values.extend(value.values() if isinstance(value, dict) else [value])
        rows.append(
            {
                "Arm": arm,
                "Seeds": len(part),
                "Selected unit": part.selected_unit.iloc[0],
                "Selected range": f"{min(values)}-{max(values)}" if values else "500-tree cap",
                "Max epochs/BA": 30 if not arm.endswith("lgbm") else "n/a",
                "Executed gradient steps (sum seeds)": int(part.gradient_steps.sum())
                if not arm.endswith("lgbm")
                else "n/a (tree learner)",
                "Selected-fit task seconds (sum seeds)": float(part.fit_seconds.sum()),
            }
        )
    return pd.DataFrame(rows)


def build(destination):
    la = ROOT / "outputs/leakage/tables"
    cs = ROOT / "outputs/cold_start/val"
    ladder = pd.read_csv(la / "leakage_ladder.csv")
    ba = pd.read_csv(la / "per_ba.csv")
    cold = pd.read_csv(cs / "per_ba.csv")
    choices = read_json("outputs/cold_start/val/frozen_choices.json")
    if len(cold) != 660:
        raise ValueError("The report requires complete cold-start validation")
    sections = [
        "# SAFE-GRID completed development, validation and preregistration report\n",
        f"Generated {datetime.now(timezone.utc).isoformat()}. Canonical checkout: `{ROOT}`. "
        "All results below are 2024 validation selection results, not sealed holdout evidence. "
        "No pushes were made. The 2025/2026 target values remain sealed. "
        "Federated experiments are single-host in-process simulations on public data, "
        "not utility deployments.\n",
        "Disclosure: a unit-documentation search unexpectedly returned a public November-2026 "
        "U.S. aggregate-demand snippet outside the registered period/cohort. No registered BA "
        "holdout target value was obtained, and it was not used for selection/scoring. The "
        "pinned 2022 CSV header directly establishes MW units. "
        + link("outputs/unit_check_and_exposure_log.json", "Exposure and unit-check receipt")
        + ".\n",
        "## Completion and interpretation\n",
        "v5 Steps 1-3, the six-arm T0 gate and all eight approved station changes are complete. "
        "Literature verification, leakage/HRRR/cold-start code, all seven leakage cells and the "
        "full validation cold-start study are complete. Positive FL superiority is not assumed. "
        "Publication readiness still requires approved preregistration, sealed evaluation, "
        "outcome-aligned manuscript revision and the later release/reproduction steps.\n",
        "## Local commits and changed files\n",
    ]
    revisions = [
        "ee678db",
        "018cfd6",
        "d7a4f5b",
        "ce5daeb",
        "0c463aa",
        "9dde983",
        "07b96ad",
        "2b44769",
        "45d3f57",
        "841c815",
        "5ff07db",
        "e330f81",
        "7bd529a",
        "62a2912",
    ]
    for title in (
        "Complete seven-cell leakage and cold-start validation",
        "Draft frozen Paper B preregistration for author approval",
    ):
        found = git("log", "-1", "--format=%H", f"--grep=^{title}$")
        if found:
            revisions.append(found)
    for revision in revisions:
        description = git("show", "-s", "--format=%H %s", revision)
        files = git("show", "--format=", "--name-only", revision).splitlines()
        sections.append(
            f"- **{description}**\n\n  Changed: "
            + ", ".join(f"`{name}`" for name in files if name)
            + ".\n"
        )
    sections += [
        "## Tests and integrity\n",
        "The complete isolated suite passed **140 tests**, with **0 failures** and two existing "
        "NumPy horizon warnings. The final targeted cold-start/tier/resource checks "
        "passed 23 tests. "
        "Earlier failures included an incomplete synthetic projection fixture and optional-library "
        "test mocking; both were fixed. Initial parallel fits also hit Windows commit-memory "
        "limits; completed fits were retained and unfinished jobs resumed. These failures are "
        "not counted as poor model scores.\n",
        link("outputs/novelty-tests-20261111.txt", "Full test log")
        + " · "
        + link("outputs/results_integrity_20261111.json", "Results integrity receipt")
        + "\n",
    ]
    integrity = read_json("outputs/results_integrity_20261111.json")
    sections.append(
        f"All **{integrity['matched_files']}** existing `results/` files match the pre-work ZIP "
        f"by SHA-256; changed/removed/added files: {len(integrity['changed_files'])}/"
        f"{len(integrity['removed_files'])}/{len(integrity['added_files'])}. "
        "No files were deleted.\n"
    )
    sections.append(
        "Backup: "
        "`C:/Users/manoj/Desktop/Freevidya/SAFE-GRID-backup-20261109-230729.zip`, "
        "364343 entries, SHA-256 "
        "`de52fa6c9ff6ab98e5ae2a8e785703119cbd111a2c98c24540210538822bafe0`.\n"
    )
    manifest = read_json("outputs/publication/daily-replication-v1/manifest.json")
    publication = []
    for name in (
        "experiment.py",
        "PROTOCOL.md",
        "evaluate.py",
        "explain_sensitivity.py",
        "test_protocol.py",
    ):
        content = subprocess.check_output(
            ["git", "show", f"paper-a-daily:legacy/v1_code/publication/{name}"], cwd=ROOT
        )
        digest = hashlib.sha256(content).hexdigest()
        expected = manifest["source_sha256"].get(name)
        publication.append(
            {
                "File": name,
                "SHA-256": digest,
                "Manifest": "MATCH"
                if expected == digest
                else "UNKNOWN: no manifest entry"
                if expected is None
                else "MISMATCH",
            }
        )
    sections.append(table(pd.DataFrame(publication)))
    sections += [
        "## Data, stations and coverage\n",
        "The development calendar has 522720 rows across 20 BAs: 347040 train and "
        "175680 validation rows. Missing/nonpositive targets are retained as NaN (771 "
        "train, 247 validation). The seven-cell common cohort has 339826 train and "
        "174403 validation rows. It excludes 8491 calendar rows, including 6791 "
        "additional rows after target/seasonal-reference eligibility. No BA is "
        "excluded.\n",
    ]
    coverage = read_json("data/processed/eia930_v5_t0_coverage.json")
    weather = read_json("data/processed/eia930_v5_weather_approved_coverage.json")["per_ba"]
    rows = []
    for operator, splits in coverage["per_ba"].items():
        rows.append(
            {
                "BA": operator,
                **{
                    f"{split} missing %": splits[split]["missing_hour_pct"]
                    for split in ("train", "val", "H1", "H2")
                },
                "Weather raw missing %": weather[operator]["missing_pct"],
                "After <=3h forward fill %": weather[operator]["remaining_missing_pct"],
            }
        )
    sections += [
        table(pd.DataFrame(rows), decimals=3),
        "H1/H2 percentages concern timestamp coverage only. Demand-value completeness "
        "is UNKNOWN because those columns were not read. Train: 2022-01-08 through "
        "2023-12-31; validation: 2024; H1: 2025; H2: 2026-01 through 2026-10.\n",
        "Common-mask unusable percentages below include additional feature/legacy/comparator "
        "requirements, unlike timestamp missingness. SRP and FPL have substantial training "
        "losses; the extra primary-eligibility experiment below checks sensitivity. CS retains "
        "the main matched cohort.\n",
        table(
            pd.read_csv(la / "common_cohort_coverage.csv").pivot(
                index="ba_id", columns="split", values="unusable_pct_for_common_mask"
            ),
            decimals=3,
        ),
        "Enabled changes: BPAT Portland WBAN 24229; CPLE Raleigh-Durham 13722; LGEE "
        "Louisville 93821; NEVP Las Vegas 23169; PSCO Denver 03017; SRP Phoenix 23183; "
        "PACE Salt Lake City 24127; DUK Charlotte 13881. PACE is GHCN USW00024127 / "
        "ISD 72572024127. "
        "[NCEI station "
        "inventory](https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv) · [Salt "
        "Lake City "
        "station](https://www.ncei.noaa.gov/cdo-web/datasets/GHCND/stations/GHCND%3AUSW"
        "00024127/detail). No seasonal proxy is used. FPC uses real observations from "
        "the same airport when LCD is incomplete.\n",
    ]
    gate = read_json("outputs/publication/eia930-v5-validation-gate.json")
    sections += [
        "## Earlier six-arm T0 gate\n",
        "This historical one-seed gate normalizes by mean validation load, whereas the "
        "novelty tables normalize by mean training load. Do not directly compare their "
        "numeric nMAEs. Both federated arms failed its 3% improvement screen.\n",
        table(100 * pd.DataFrame(gate["per_ba_nmae"]), decimals=3),
        table(
            pd.DataFrame(
                {
                    "Arm": list(gate["median_nmae"]),
                    "Median nMAE %": [100 * x for x in gate["median_nmae"].values()],
                    "Harm share %": [
                        100 * gate["harm_share_vs_lightgbm"][arm] for arm in gate["median_nmae"]
                    ],
                }
            ),
            decimals=3,
        ),
        link(
            "outputs/publication/eia930-v5-validation-gate.json",
            "Gate metrics and detailed training budgets",
        )
        + "\n",
    ]
    sections += [
        "## Literature evidence and claim scope\n",
        "The search window is 2017-2026, with mandatory methodological seeds and "
        "the documented Fay (2010) backward-search timing exception.\n",
        "53 queries/attempts are logged with dates and known counts. OpenAlex returned "
        "774 records, 735 unique IDs; version merging and explicit/backward additions "
        "yielded 744 screening records. There are 34 included inspected reports (30 "
        "energy and four methodological reports), representing 33 study families; one "
        "inspected report was excluded. Another 281 records await manual screening, "
        "427 were not prioritized by title triage, and one required seed awaits full "
        "text. All 43 bibliography entries have verified primary-source metadata. This "
        "is a bounded review, not an exhaustive systematic review. Missing database "
        "counts are UNKNOWN, never fabricated.\n",
        link("lit_review/query_log.csv", "Search log")
        + " · "
        + link("lit_review/screening_log.csv", "Screening log")
        + " · "
        + link("lit_review/extraction.csv", "Full-text extraction")
        + " · "
        + link("lit_review/novelty_matrix.md", "Ten closest papers and overlap evidence")
        + "\n",
    ]
    closest = [
        (
            "Ristovska et al. 2026",
            "https://doi.org/10.1016/j.egyai.2026.100815",
            "Building cold start and federation/personalization decomposition already exist.",
        ),
        (
            "BuildingsBench 2023",
            "https://proceedings.nips.cc/paper_files/paper/2023/file/3f17bf868966df01ca"
            "125e5bbc9ee24e-Paper-Datasets_and_Benchmarks.pdf",
            "Large load-transfer benchmark with strong LightGBM controls.",
        ),
        (
            "Fay and Ringwood 2010",
            "https://doi.org/10.1109/TPWRS.2009.2038704",
            "System-load effects of forecast-weather error precede this audit.",
        ),
        (
            "Widmer et al. 2023",
            "https://doi.org/10.1016/j.egyai.2023.100253",
            "Local, central, federated and personalized paired comparisons precede this study.",
        ),
        (
            "Taik and Cherkaoui 2020",
            "https://doi.org/10.1109/ICC40277.2020.9148937",
            "Excluded-household evaluation and local fine-tuning are established.",
        ),
        (
            "Briggs et al. 2022",
            "https://doi.org/10.1109/OAJPE.2022.3206220",
            "FL/clustering pretraining and personalization controls are established.",
        ),
        (
            "Barja-Martinez et al. 2025",
            "https://doi.org/10.1109/TIA.2024.3462668",
            "Limited-history local/global/personalized comparisons are established.",
        ),
        (
            "Bose et al. 2024",
            "https://arxiv.org/abs/2404.01517",
            "Personalized shared layers and communication savings precede this study.",
        ),
        (
            "Moon et al. 2020",
            "https://doi.org/10.3390/en13040886",
            "Donor-excluded cold-start transfer with tree models is established.",
        ),
        (
            "Hooshmand and Sharma 2019",
            "https://doi.org/10.1145/3307772.3328284",
            "Pretraining, zero shot, fine-tuning and target scaling are established.",
        ),
    ]
    sections.extend(f"- [{name}]({url}): {overlap}\n" for name, url, overlap in closest)
    sections += [
        "Proposed scope: evaluate operator-forecast inputs, observed versus archived "
        "forecast weather and lag construction across 20 BAs; compare leave-one-BA-out "
        "onboarding under 30/90/365-day histories; report paired operator ratios and "
        "harm shares. These are empirical extensions, not new FL algorithms or a new "
        "general decomposition. "
        + link("lit_review/claims_final.md", "Exact permitted claim sentences")
        + ". Tang et al. 2023 (10.1016/j.apenergy.2023.120860) remains UNKNOWN at "
        "protocol level because its full text was inaccessible; it supports no "
        "absence/priority claim.\n",
        "## HRRR evidence\n",
        "Verified bucket `noaa-hrrr-bdp-pds`, path "
        "`hrrr.YYYYMMDD/conus/hrrr.tHHz.wrfsfcfFF.grib2`, `.idx`-bounded 2 m "
        "temperature messages. Nearest grid cells use the approved station "
        "coordinates. [NOAA registry "
        "entry](https://registry.opendata.aws/noaa-hrrr-pds/) · "
        + link("docs/DATASET_CARD_hrrr.md", "Dataset card")
        + ".\n",
    ]
    availability = read_json("data/raw/hrrr/availability_summary.json")
    sections.append(table(pd.DataFrame(availability["cycles"]), decimals=4))
    sections += [
        "The sample contains 408 file headers across 2024-2026 (204 for each cycle), "
        "with zero late 12Z files at any BA cutoff. Archive LastModified is a "
        "conservative availability proxy, not a historical ingestion SLA. Development "
        "extraction completed 1089 source days, 522720 rows and 20 BAs: no duplicate "
        "BA/target keys, late issue times or late file timestamps. Every BA has "
        "exactly one earlier-06Z fallback (source 2022-08-11, target August 12), 24 "
        "fallback hours and zero missing origins. No BA exceeds the 2% threshold. The "
        "12Z objects were replaced later and conservatively rejected.\n",
        "All ten randomly selected station values matched a full GRIB decode exactly "
        "(0.0 F difference, 0.1 F tolerance). Logged successful range-message bytes "
        "total 36444889708; this excludes additional retry/restart traffic. The final "
        "UTC weather timestamps reach January 1, 2025 only to cover local December 31, "
        "2024; no 2025 demand targets were read.\n",
        "## Leakage cells: validation only\n",
        "nMAE values below are percentages of mean training load. Neural rows first "
        "average five seeds within BA; tree arms have one seed. DF-in and observed "
        "weather are availability-oracle diagnostics. EIA is a late-available "
        "reference, not an origin-available input in the primary cell.\n",
    ]
    observed = ladder[ladder.screen == "all"]
    sections.append(
        table(
            100
            * observed[observed.arm.isin(ARMS)]
            .pivot(index="cell", columns="arm", values="median")
            .loc[list(CELLS)],
            decimals=3,
        )
    )
    sections.append(
        "Harm below means any higher BA nMAE than local LightGBM (percent of BAs). The "
        "separate >2% harm definition is also retained in the CSV.\n"
    )
    sections.append(
        table(
            100
            * observed[observed.arm.isin(ARMS)]
            .pivot(index="cell", columns="arm", values="harm_share_vs_local_lgbm")
            .loc[list(CELLS)],
            decimals=0,
        )
    )
    sections.append("Primary-cell per-BA nMAE (%):\n")
    sections.append(
        table(
            100
            * ba.query("cell == 'dfout_wfcst' and screen == 'all'").pivot(
                index="ba_id", columns="arm", values="nmae"
            ),
            decimals=3,
        )
    )
    effects = pd.read_csv(la / "effects.csv").query("screen == 'all'")
    sections += [
        "### Paired effects\n",
        "Each ratio is numerator/denominator within BA; intervals are 10000 paired BA "
        "bootstrap resamples. Ratios below one mean the numerator has lower error.\n",
        table(effects[["effect", "arm", "median", "ci_lower", "ci_upper"]]),
        "### Claim inflation and quality sensitivity\n",
    ]
    primary_arm = (
        observed[(observed.cell == "dfout_wfcst") & observed.arm.isin(ARMS)]
        .sort_values("median")
        .iloc[0]
        .arm
    )
    claims = pd.read_csv(la / "claim_inflation.csv")
    sections.append(
        f"The following fixed arm is selected in the primary cell: `{primary_arm}`. "
        "Positive percentages mean improvement over the EIA reference.\n"
    )
    sections.append(
        table(
            claims[(claims.arm == primary_arm) & (claims.screen == "all")]
            .groupby("cell")[
                ["pooled_improvement_pct", "median_ba_improvement_pct", "bas_beating_df"]
            ]
            .mean(),
            decimals=3,
        )
    )
    sections.append(
        table(
            ladder[(ladder.cell == "dfout_wfcst") & ladder.arm.isin(ARMS)][
                ["arm", "screen", "median", "harm_share_vs_local_lgbm"]
            ]
            .assign(
                median=lambda data: 100 * data["median"],
                harm_share_vs_local_lgbm=lambda data: 100 * data.harm_share_vs_local_lgbm,
            )
            .rename(
                columns={"median": "Median nMAE (%)", "harm_share_vs_local_lgbm": "Harmed BAs (%)"}
            )
        )
    )
    sections += [
        link("outputs/leakage/tables/df_quality_counts.csv", "Flagged BA-day counts")
        + ": quality flags use a training-fixed five-times-median daily EIA-error "
        "threshold plus missing/nonpositive forecasts. Flags are not used in model "
        "selection. All 20 BAs remain represented after screening.\n",
        "Legacy scoring references were corrected to the same exact-timestamp 168-hour "
        "comparator and training MASE denominator as all other cells. All 24 originals "
        "and SHA receipts are retained under `outputs/leakage/reference_corrections/`; "
        "model yhat arrays and model nMAE are unchanged.\n",
        "These are revised-protocol comparisons, not an exact replication of the old "
        "25.3% headline. Neural DF contrasts also change the residual anchor. The legacy "
        "contrast includes row dropping, duplicated civil-hour handling and unrestricted "
        "row shifts; it does not isolate DST alone. Forecast/observed grid-versus-station "
        "representativeness and per-cell tuning also limit causal interpretation.\n",
        "### Primary-eligibility coverage sensitivity\n",
        "The secondary run restores all rows usable by the deployable primary tier, without "
        "conditioning on EIA-forecast or observed-weather availability. Hyperparameters stay "
        "fixed from the main primary cell; early stopping uses the expanded validation set. "
        "Its full-row nMAE has its own training denominator. Shared-row ratios use the main "
        "denominator and identical target rows; these compare fitting protocols rather than "
        "a pure causal mask effect. No main or cold-start choice is changed.\n",
        table(
            pd.read_csv(ROOT / "outputs/leakage_primary_sensitivity/summary.csv")
            .assign(
                median_nmae_all_primary_eligible=lambda data: (
                    100 * data.median_nmae_all_primary_eligible
                )
            )
            .rename(columns={"median_nmae_all_primary_eligible": "Median nMAE (%)"})
        ),
        link(
            "outputs/leakage_primary_sensitivity/cohort_drop_reasons.csv", "Exact mask-drop counts"
        )
        + " · "
        + link("outputs/leakage_primary_sensitivity/cohort_coverage.csv", "Restored row counts")
        + "\n",
        "### Training budgets\n",
        "Every neural full-history arm has the same 30-epoch maximum per BA; Ditto "
        "spends two global and one personal epoch per round. Validation patience is "
        "three epochs/rounds, and all executed gradient steps are logged. Selected "
        "epoch counts can differ across local BAs and seeds.\n",
        table(budget_summary(la / "training_budgets.csv"), decimals=2),
        link("outputs/leakage/tables/training_budgets.csv", "Per-cell/arm/seed training budgets")
        + " · "
        + link("outputs/leakage/tables/selection_budgets.csv", "Every grid candidate and duration")
        + " · "
        + link("outputs/leakage/tables/frozen_settings.json", "Frozen settings")
        + "\n",
        "## Cold-start gate and full validation\n",
    ]
    gate_table = pd.read_csv(ROOT / "outputs/cold_start_gate/val/gate_per_ba.csv")
    for name in ("local_lgbm", "pool_ft", "fed_ft", "fed_prox_ft"):
        gate_table[name] *= 100
    sections += [
        "The April-1/k30/seed0 pooled-transfer gate fails: median pooled/local ratio "
        "0.9956067; eight of 20 BAs improve by at least 5%, below the required twelve. "
        "Full validation nevertheless follows the specified negative-result path. The "
        "author decides whether this remains a headline contribution.\n",
        "Gate nMAEs are percentages; the last column is a dimensionless ratio.\n",
        table(gate_table),
        "Full validation has 7920 arm-fold rows: 20 BAs x four dates x three seeds x "
        "three histories x eleven arms. All 19 donors exclude the target. Ratios are "
        "formed per onboarding after averaging seeds, then averaged within BA across "
        "onboarding dates before BA medians. Local-best and per-k global arm choices "
        "are frozen in the preregistration.\n",
        "Zero-shot means no model-weight updates; its target normalization still uses "
        "the label-derived k-day fitting history. It is not zero target observations. "
        "Shared preprocessing/normalization is outside per-variant timers, and model "
        "traffic is computed payload accounting rather than a metered network trial.\n",
    ]
    sections.append(
        table(
            100 * cold.pivot_table(index="arm", columns="k", values="nmae", aggfunc="median"),
            decimals=3,
        )
    )
    for k in (30, 90, 365):
        sections.append(f"### Per-BA nMAE (%) at k={k}\n")
        sections.append(
            table(
                100 * cold[cold.k == k].pivot(index="ba_id", columns="arm", values="nmae"),
                decimals=3,
            )
        )
    sections += [
        "### Transfer/federation/personalization breakdown\n",
        "TG = local-best/pool-FT; FC = Fed-FT/pool-FT; PE = "
        "Fed-FT/selected-personalized; NFB = local-best/selected-federated-or-hybrid. "
        "TG/PE/NFB above one indicate gain; FC below one indicates lower federation "
        "cost. Gain harm is strictly below 0.98, not the reciprocal of a 1.02 error "
        "threshold.\n",
        "Gain and error ratios are averaged separately across onboarding dates; "
        "one aggregate cannot be inverted to obtain the other or a percentage error reduction.\n",
        table(
            pd.read_csv(cs / "decomposition.csv").query("quantity in ['TG','FC','PE','NFB']")[
                ["k", "quantity", "median", "ci_lower", "ci_upper", "harm_share"]
            ]
        ),
        table(
            pd.DataFrame(choices["hypotheses_descriptive"])[
                ["hypothesis", "p_raw_descriptive", "p_holm_descriptive"]
            ],
            decimals=6,
        ),
        "The four Holm-adjusted validation p values are descriptive after model "
        "selection, not confirmatory evidence. H3 averages ratios over all "
        "k/onboarding dates within BA. Per-BA history coverage, load variability and "
        "training-weather climate distances are reported as descriptive associations "
        "only.\n",
        "The original v4 fixed Fed-FT/local-LightGBM criterion is retained below as "
        "a descriptive secondary analysis; it is distinct from the latest CS.4 selected-arm NFB.\n",
        table(pd.read_csv(cs / "v4_original_secondary.csv")),
        "The added 50/50 local-plus-pooled control uses already-saved validation predictions "
        "and changes no selected arm or primary hypothesis. Its paired comparison does not "
        "establish a federation-specific advantage for the positive 30-day hybrid result.\n",
        table(
            pd.read_csv(cs / "hybrid_control_summary.csv")[
                ["k", "quantity", "median", "ci_lower", "ci_upper", "harm_share", "harm_definition"]
            ]
        ),
        link(
            "outputs/cold_start/val/per_ba_characteristics.csv", "History/load/climate descriptors"
        )
        + " · "
        + link("outputs/cold_start/val/descriptive_associations.csv", "Descriptive associations")
        + " · "
        + link("outputs/cold_start/val/bytes.csv", "Per-arm bytes and durations")
        + "\n",
        "## Compute and artifacts\n",
    ]
    la_compute = read_json("outputs/leakage/tables/compute_summary.json")
    durations = {**la_compute, **{key: value for key, value in choices.items() if "seconds" in key}}
    sections.append(
        table(
            pd.DataFrame(
                {"Measure": list(durations), "Value": [str(x) for x in durations.values()]}
            )
        )
    )
    sections += [
        "Time sums are measured task durations under concurrent execution, not elapsed "
        "wall time, isolated latency or metered CPU-core hours. Cached fits are "
        "counted once; incomplete failed/terminated fit time is UNKNOWN and excluded. "
        "Donor pretraining, target onboarding, continuing-donor traffic and pooled "
        "raw-array bytes are distinct quantities. Torch workers use one CPU thread; "
        "worker defaults account for both physical RAM and Windows commit headroom. No "
        "synthetic work is used to inflate CPU utilization.\n",
        "Five exportable PDF/PNG figures were rendered and visually checked. "
        + " · ".join(
            link(f"figures/{name}.pdf", name)
            for name in (
                "leakage_waterfall",
                "per_ba_ratio_vs_df",
                "ratio_vs_k",
                "harm_share",
                "decomposition_bars",
            )
        )
        + ".\n",
        "## Draft preregistration and remaining author decisions\n",
    ]
    prereg = ROOT / "configs/prereg_b.yaml"
    if prereg.exists():
        digest = hashlib.sha256(prereg.read_bytes()).hexdigest()
        sections += [
            link("configs/prereg_b.yaml", "Draft prereg_b.yaml") + f"\n\nSHA-256: `{digest}`.\n",
            "**STOPPED FOR AUTHOR APPROVAL.** Approve this exact hash before any "
            "holdout target access. The draft explicitly proposes the latest CS.4 NFB "
            "criterion as primary and retains v4's fixed Fed-FT/LightGBM criterion as "
            "secondary; this amendment also requires explicit author approval. No "
            "approved freeze has been created.\n",
        ]
    else:
        sections.append(
            "The validation settings are frozen; Task F must write the draft and "
            "SHA-256 before requesting approval. No holdout access is authorized.\n"
        )
    sections += [
        "After approval: configure the guarded H1 scoring run, then H2 with its "
        "matching H1 receipt; complete manuscript and author-query updates, standalone "
        "benchmark reproduction, datasheet/licence decisions and draft DOI "
        "reservation. Current development runners deliberately refuse non-validation "
        "execution even after the guard until that scoring configuration is "
        "implemented. Repo-owner consent, authorship, venue/employer review and any "
        "public release remain author decisions.\n",
        "Literature limits: obtain the Tang full text and complete any desired "
        "institutional/manual follow-up before priority claims. Forecast/observed "
        "weather use one representative station and a nearby model grid point per BA, "
        "which introduces representativeness differences. BA-bootstrap uncertainty "
        "treats operators as resampling units and does not model all spatial "
        "dependence. No formal privacy or economic benefit is established.\n",
    ]
    sections.append(
        "Demand availability uses a modeled one-hour publication lag on a pinned "
        "retrospective release. Historical as-of demand vintages were not reconstructed; "
        "the study does not establish an exact real-time ingestion or revision guarantee.\n"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(sections), encoding="utf-8")
    print(json.dumps({"report": str(destination), "bytes": destination.stat().st_size}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "review-docs/SAFE-GRID Completed Validation and Preregistration Report.md",
    )
    build(parser.parse_args().out)
