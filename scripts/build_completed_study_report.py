"""Build an evidence-linked report and scientific figures after both verified holdouts."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from safegrid.data.holdout import require_holdout_authorization
from safegrid.evaluation.frozen_models import file_sha256, verify_registered_inputs

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"val": "#777777", "H1": "#0072B2", "H2": "#D55E00"}


def markdown(frame):
    def value(v):
        if pd.isna(v):
            return "UNKNOWN"
        if isinstance(v, (float, np.floating)):
            return f"{v:.6f}"
        return str(v).replace("|", "/").replace("\n", " ")

    return "\n".join(
        [
            "| " + " | ".join(map(str, frame.columns)) + " |",
            "| " + " | ".join(["---"] * len(frame.columns)) + " |",
            *(
                "| " + " | ".join(value(v) for v in row) + " |"
                for row in frame.itertuples(index=False, name=None)
            ),
        ]
    )


def evidence_link(path):
    return f"[{path.name}](<{path.resolve().as_posix()}>)"


def load_tables(split):
    if split == "val":
        leakage, cold = ROOT / "outputs/leakage", ROOT / "outputs/cold_start/val"
    else:
        base = ROOT / f"outputs/holdout/{split}"
        leakage, cold = base / "leakage", base / f"cold_start/{split}"
    return {
        "leakage": leakage,
        "cold": cold,
        "ladder": pd.read_csv(leakage / "tables/leakage_ladder.csv"),
        "effects": pd.read_csv(leakage / "tables/effects.csv"),
        "per_ba": pd.read_csv(leakage / "tables/per_ba.csv"),
        "cold_per_ba": pd.read_csv(cold / "per_ba.csv"),
        "ratios": pd.read_csv(cold / "per_ba_ratios.csv"),
        "decomposition": pd.read_csv(cold / "decomposition.csv"),
        "hybrid": pd.read_csv(cold / "hybrid_control_summary.csv"),
    }


def save_figure(fig, folder, name):
    fig.tight_layout()
    fig.savefig(folder / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(folder / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def manuscript(tables, folder):
    template = (ROOT / "paper/paper_b_template.md").read_text(encoding="utf-8")
    abstract, full, cold, hypotheses, controls, secondary = [], [], [], [], [], []
    for split in ["H1", "H2"]:
        table = tables[split]
        primary = table["ladder"].query("cell == 'dfout_wfcst' and screen == 'all'")
        net = table["decomposition"].query("quantity == 'NFB'").set_index("k")
        row = net.loc[30]
        abstract.append(
            f"At 30 days in {split}, the selected hybrid's local/model error ratio is "
            f"{row['median']:.4f} (95% BA interval {row.ci_lower:.4f}–{row.ci_upper:.4f}); "
            f"{int(round(row.harm_share * row.n_bas))} of {int(row.n_bas)} BAs are harmed "
            "under the registered gain-ratio threshold of 0.98."
        )
        full.append(
            primary.assign(split=split)[
                ["split", "arm", "median", "ci_lower", "ci_upper", "harm_share_vs_local_lgbm"]
            ]
        )
        cold.append(
            net.reset_index().assign(split=split)[
                ["split", "k", "median", "ci_lower", "ci_upper", "harm_share"]
            ]
        )
        hypotheses.append(
            pd.read_csv(table["cold"] / "hypotheses.csv").assign(split=split)[
                [
                    "split",
                    "hypothesis",
                    "median",
                    "ci_lower",
                    "ci_upper",
                    "p_holm",
                    "practical_pass",
                    "confirmatory_pass",
                ]
            ]
        )
        controls.append(
            table["hybrid"]
            .query("quantity == 'fed_hybrid/pool_hybrid'")
            .assign(split=split)[["split", "k", "median", "ci_lower", "ci_upper", "harm_share"]]
        )
        secondary.append(
            pd.read_csv(table["cold"] / "v4_original_secondary.csv").assign(split=split)[
                [
                    "split",
                    "k",
                    "median",
                    "ci_lower",
                    "ci_upper",
                    "any_error_harmed_BAs",
                    "v4_secondary_practical_pass",
                ]
            ]
        )
    combined_hypotheses = pd.concat(hypotheses)
    for hypothesis, description in [("H1", "Full-history Ditto"), ("H2@90", "90-day cold start")]:
        if not combined_hypotheses.query("hypothesis == @hypothesis").confirmatory_pass.any():
            abstract.append(f"{description} criteria fail in both years.")
    comparison = pd.concat(controls).query("k == 30")
    if ((comparison.ci_lower <= 1) & (comparison.ci_upper >= 1)).all():
        abstract.append(
            "A secondary local/pooled hybrid has similar median accuracy; "
            "its paired comparison intervals include one in both years, "
            "so federation-specific superiority is not established."
        )
    body = [
        "Table 1. Common-cohort full-history primary cell. nMAE medians and 95% BA intervals; "
        "harm share is any higher error than local LightGBM.",
        "",
        markdown(pd.concat(full)),
        "",
        "Table 2. Frozen selected-arm cold-start net benefit, local error / federated-arm error. "
        "Harm share uses BA gain ratio <0.98.",
        "",
        markdown(pd.concat(cold)),
        "",
        "Table 3. Registered hypotheses with Holm-adjusted p-values and practical criteria. "
        "H1 is primary; H2 repeats these fixed comparisons for robustness.",
        "",
        markdown(combined_hypotheses),
        "",
        "Table 4. Secondary federated-hybrid / pooled-hybrid error ratio. "
        "Harm share uses a ratio >1.02; this is descriptive.",
        "",
        markdown(pd.concat(controls)),
        "",
        "Table 5. Original fixed FedAvg fine-tuned/local-LightGBM criterion, retained as "
        "secondary. Ratios above one indicate higher error than local training.",
        "",
        markdown(pd.concat(secondary)),
        "",
    ]
    for number, name, caption in [
        (1, "leakage_ladder", "Input timing ladder for the fixed local LightGBM reference"),
        (2, "cold_start_gain_and_harm", "Cold start net benefit and harm across target histories"),
        (3, "fixed_pooled_hybrid_control", "Fixed local and pooled hybrid control"),
        (4, "paired_ba_results", "Paired authority outcomes with frozen choices"),
        (5, "per_ba_ratio_vs_df", "Later information operator forecast comparison"),
        (6, "timing_effects", "Paired input timing contrasts for local LightGBM"),
    ]:
        body += [f"![Figure {number}. {caption}](figures/{name}.png)", ""]
    rendered = template.replace("{{ABSTRACT_RESULTS}}", " ".join(abstract))
    rendered = rendered.replace("{{RESULT_TABLES}}", "\n".join(body))
    if "{{" in rendered:
        raise ValueError("Unresolved manuscript result field")
    (folder / "PAPER_B.md").write_text(rendered, encoding="utf-8")


def figures(tables, folder):
    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42}
    )
    order = [split for split in ["val", "H1", "H2"] if split in tables]
    held = [split for split in ["H1", "H2"] if split in tables]
    if not held:
        raise ValueError("Holdout figure previews require at least one completed holdout")
    cells = [
        "legacy_rowshift",
        "dfin_wobs",
        "dfin_wfcst",
        "dfin_wnone",
        "dfout_wobs",
        "dfout_wfcst",
        "dfout_wnone",
    ]
    labels = [
        "Legacy row shift*",
        "DF in / observed*",
        "DF in / forecast*",
        "DF in / none*",
        "DF out / observed oracle*",
        "DF out / forecast",
        "DF out / none",
    ]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for offset, split in enumerate(order):
        rows = tables[split]["ladder"].query("arm == 'local_lgbm' and screen == 'all'")
        rows = rows.set_index("cell").loc[cells]
        y = np.arange(len(cells)) + (offset - 1) * 0.18
        ax.errorbar(
            rows["median"],
            y,
            xerr=np.array([rows["median"] - rows.ci_lower, rows.ci_upper - rows["median"]]),
            fmt="o",
            capsize=2,
            color=COLORS[split],
            label=split,
        )
    ax.set(
        yticks=np.arange(len(cells)),
        yticklabels=labels,
        xlabel="Median BA nMAE with 95% BA bootstrap interval",
        title="Input timing audit with the fixed local LightGBM reference",
    )
    ax.invert_yaxis()
    ax.legend()
    fig.text(
        0.03,
        0.01,
        "* Diagnostic input timing; observed target-hour weather is an oracle. "
        "Validation was used for selection.",
        fontsize=8,
    )
    save_figure(fig, folder, "leakage_ladder")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for split, table in tables.items():
        data = table["decomposition"].query("quantity == 'NFB'").sort_values("k")
        axes[0].errorbar(
            data.k,
            data["median"],
            yerr=np.array([data["median"] - data.ci_lower, data.ci_upper - data["median"]]),
            fmt="o-",
            capsize=3,
            color=COLORS[split],
            label=split,
        )
        axes[1].plot(data.k, 100 * data.harm_share, "o-", color=COLORS[split], label=split)
    axes[0].axhline(1, color="black", lw=0.8)
    axes[0].axhline(1.05, color="black", ls=":", lw=0.8)
    axes[0].set(
        ylabel="Local error / frozen selected federated-arm error", title="Cold-start net benefit"
    )
    axes[1].axhline(20, color="black", ls=":", lw=0.8)
    axes[1].set(ylabel="BAs harmed by more than 2% (%)", title="Paired BA harm share")
    for ax in axes:
        ax.set(xlabel="Target history (days)", xticks=[30, 90, 365])
        ax.legend()
    save_figure(fig, folder, "cold_start_gain_and_harm")
    fig, ax = plt.subplots(figsize=(7, 4))
    for offset, split in enumerate(order):
        source = tables[split]["hybrid"]
        label = "fed_hybrid_over_pooled_hybrid" if split == "val" else "fed_hybrid/pool_hybrid"
        data = source.loc[source.quantity == label].sort_values("k")
        ax.errorbar(
            data.k + (offset - 1) * 4,
            data["median"],
            yerr=np.array([data["median"] - data.ci_lower, data.ci_upper - data["median"]]),
            fmt="o",
            capsize=3,
            color=COLORS[split],
            label=split,
        )
    ax.axhline(1, color="black", lw=0.8)
    ax.set(
        xlabel="Target history (days)",
        xticks=[30, 90, 365],
        ylabel="Federated hybrid error / pooled hybrid error",
        title="Fixed 50/50 hybrid control (secondary descriptive analysis)",
    )
    ax.legend()
    save_figure(fig, folder, "fixed_pooled_hybrid_control")
    fig, axes = plt.subplots(1, 2, figsize=(10, 6))
    for offset, split in enumerate(held):
        full = tables[split]["per_ba"].query("cell == 'dfout_wfcst' and screen == 'all'")
        full = full.pivot(index="ba_id", columns="arm", values="nmae").sort_index()
        paired = tables[split]["ratios"].query("k == 30").set_index("ba_id").loc[full.index]
        y = np.arange(len(full)) + (offset - 0.5) * 0.22
        axes[0].plot(full.ditto / full.local_lgbm, y, "o", color=COLORS[split], label=split)
        axes[1].plot(paired.NFB, y, "o", color=COLORS[split], label=split)
    for ax in axes:
        ax.set(yticks=np.arange(len(full)), yticklabels=full.index)
        ax.axvline(1, color="black", lw=0.8)
        ax.legend()
    axes[0].set(xlabel="Ditto error / local LightGBM error", title="Full history")
    axes[1].set(xlabel="Local error / selected federated error", title="Cold start at 30 days")
    save_figure(fig, folder, "paired_ba_results")
    fig, ax = plt.subplots(figsize=(9, 6))
    for offset, split in enumerate(held):
        for screened, marker in [(False, "o"), (True, "x")]:
            screen = "quality_screened" if screened else "all"
            values = tables[split]["per_ba"].query("cell == 'dfout_wfcst' and screen == @screen")
            values = values.pivot(index="ba_id", columns="arm", values="nmae").sort_index()
            y = np.arange(len(values)) + (offset - 0.5) * 0.25 + (0.08 if screened else 0)
            ax.plot(
                values.local_lgbm / values.eia_df,
                y,
                marker,
                color=COLORS[split],
                label=f"{split} / {screen}",
            )
    ax.axvline(1, color="black", lw=0.8)
    ax.set(
        yticks=np.arange(len(values)),
        yticklabels=values.index,
        xlabel="Local LightGBM error / EIA forecast error",
        title="Later-information EIA reference with and without quality flags",
    )
    ax.legend()
    save_figure(fig, folder, "per_ba_ratio_vs_df")
    fig, ax = plt.subplots(figsize=(9, 5))
    for offset, split in enumerate(held):
        data = tables[split]["effects"].query("arm == 'local_lgbm' and screen == 'all'")
        data = data.sort_values("effect")
        y = np.arange(len(data)) + (offset - 0.5) * 0.2
        ax.errorbar(
            data["median"],
            y,
            xerr=np.array([data["median"] - data.ci_lower, data.ci_upper - data["median"]]),
            fmt="o",
            capsize=3,
            color=COLORS[split],
            label=split,
        )
    ax.axvline(1, color="black", lw=0.8)
    ax.set(
        yticks=np.arange(len(data)),
        yticklabels=data.effect,
        xlabel="Paired error ratio with 95% BA bootstrap interval",
        title="Timing contrasts for the fixed local LightGBM reference",
    )
    ax.legend()
    save_figure(fig, folder, "timing_effects")


def main(args):
    prereg = ROOT / "configs/prereg_b.yaml"
    require_holdout_authorization(
        "H2",
        prereg=prereg,
        freeze=ROOT / "configs/freeze_b.json",
        h1_receipt=ROOT / "outputs/holdout/H1/completion.json",
    )
    protocol = yaml.safe_load(prereg.read_text())
    verify_registered_inputs(ROOT, protocol)
    for split in ["H1", "H2"]:
        receipt = json.loads((ROOT / f"outputs/holdout/{split}/completion.json").read_text())
        if receipt["status"] != "complete" or receipt["prereg_sha256"] != file_sha256(prereg):
            raise PermissionError("Both overall holdout verifications must be complete")
    if args.output.exists():
        raise FileExistsError("Retain previous reports and use a new directory")
    args.output.mkdir(parents=True)
    figdir = args.output / "figures"
    figdir.mkdir()
    tables = {split: load_tables(split) for split in ["val", "H1", "H2"]}
    lines = [
        "# SAFE GRID completed approved evaluation",
        "",
        "This report records frozen validation choices and the authorized H1/H2 scoring. "
        "It does not establish journal acceptance, a public DOI or authorship consent.",
        "",
        f"Approved plan SHA-256: `{file_sha256(prereg)}`. "
        "The separate author freeze record approves the selected-arm CS.4 amendment; "
        "the unchanged plan retains its original pending-approval text.",
        "",
        "Validation is descriptive after selection. H1 is the primary evaluation; H2 is "
        "the specified later-year robustness assessment. There was no holdout-driven tuning.",
        "",
        "The full isolated suite passed 171 tests with zero failures and two existing NumPy "
        "horizon warnings after the joined-origin verifier correction. Test log: "
        + evidence_link(ROOT / "reports/holdout_preparation/pytest_final.txt"),
        "",
        "An initial verification attempt stopped on duplicate renamed origin columns. The "
        "corrected checker additionally asserts that weather/task origins agree; predictions "
        "and model settings were unchanged. H2 remained sealed until H1 verification passed.",
        "",
        "Standalone validation acceptance evidence: "
        + evidence_link(ROOT / "reports/holdout_preparation/BENCHMARK_VALIDATION.md"),
        "",
    ]
    for split, table in tables.items():
        lines += [f"## {split}", "", "### Full history in DF out and forecast weather", ""]
        primary = table["ladder"].query("cell == 'dfout_wfcst' and screen == 'all'")
        lines += [
            markdown(
                primary[
                    [
                        "arm",
                        "median",
                        "ci_lower",
                        "ci_upper",
                        "harm_share_vs_local_lgbm",
                        "harm_share_gt2pct_vs_local_lgbm",
                    ]
                ]
            ),
            "",
            evidence_link(table["leakage"] / "tables/leakage_ladder.csv"),
            "",
            "### All leakage cells and timing effects",
            "",
            markdown(
                table["ladder"]
                .query("screen == 'all'")
                .pivot(index="cell", columns="arm", values="median")
                .reset_index()
            ),
            "",
            "Fixed local LightGBM contrasts; ratios use the stated numerator/denominator:",
            "",
            markdown(
                table["effects"].query("arm == 'local_lgbm' and screen == 'all'")[
                    ["effect", "numerator", "denominator", "median", "ci_lower", "ci_upper"]
                ]
            ),
            "",
            "All arm and quality-screened timing contrasts: "
            + evidence_link(table["leakage"] / "tables/effects.csv"),
            "",
            "### Operator forecast claim inflation",
            "",
            markdown(
                pd.read_csv(table["leakage"] / "tables/claim_inflation.csv").query(
                    "arm == 'local_lgbm'"
                )[
                    [
                        "cell",
                        "screen",
                        "pooled_improvement_pct",
                        "median_ba_improvement_pct",
                        "bas_beating_df",
                        "n_bas",
                    ]
                ]
            ),
            "",
            "These percentages use a potentially later-information comparator, not a "
            "matched-cutoff superiority test. Remaining arms: "
            + evidence_link(table["leakage"] / "tables/claim_inflation.csv"),
            "",
            "### Cold start decomposition",
            "",
            markdown(
                table["decomposition"].query("quantity in ['TG','FC','PE','NFB']")[
                    ["k", "quantity", "median", "ci_lower", "ci_upper", "harm_share"]
                ]
            ),
            "",
            "Gain ratios TG/PE/NFB use harm <0.98; FC is an error ratio with harm >1.02. "
            "Seed means precede per-date ratios, date means within BA precede BA inference.",
            "",
            evidence_link(table["cold"] / "decomposition.csv"),
            "",
        ]
        for k in [30, 90, 365]:
            lines += [
                f"### Per BA cold start at {k} days",
                "",
                markdown(table["ratios"].query("k == @k")[["ba_id", "TG", "FC", "PE", "NFB"]]),
                "",
            ]
        lines += [
            "All per-arm nMAE/MASE/peak scores: " + evidence_link(table["cold"] / "per_ba.csv"),
            "",
            "### Fixed local and pooled hybrid control",
            "",
            markdown(
                table["hybrid"][["k", "quantity", "median", "ci_lower", "ci_upper", "harm_share"]]
            ),
            "",
        ]
        if split != "val":
            lines += [
                "### Registered hypotheses",
                "",
                markdown(pd.read_csv(table["cold"] / "hypotheses.csv")),
                "",
                "Original fixed FedAvg fine-tuned criterion retained as secondary:",
                "",
                markdown(pd.read_csv(table["cold"] / "v4_original_secondary.csv")),
                "",
                "### Coverage and compute evidence",
                "",
                markdown(pd.read_csv(table["leakage"] / "tables/common_cohort_coverage.csv")),
                "",
                evidence_link(ROOT / f"outputs/holdout/{split}/data/hrrr_coverage.json"),
                "",
                evidence_link(
                    ROOT / f"outputs/holdout/{split}/data/observed_weather_coverage.json"
                ),
                "",
                evidence_link(table["cold"] / "donor_budgets.csv"),
                "",
                evidence_link(table["cold"] / "compute_and_metrics.csv"),
                "",
                evidence_link(table["cold"] / "compute_summary.json"),
                "",
            ]
            donor = pd.read_csv(table["cold"] / "donor_budgets.csv")
            budget = (
                donor.groupby("family")
                .agg(
                    banks=("target", "size"),
                    donor_rows_summed_over_banks=("donor_rows", "sum"),
                    gradient_steps=("gradient_steps", "sum"),
                    model_payload_bytes=("model_bytes", "median"),
                    computed_pretraining_bytes=("pretraining_bytes", "sum"),
                    stored_fit_task_seconds=("fit_seconds_this_run", "sum"),
                )
                .reset_index()
            )
            lines += [
                "### Donor training budgets",
                "",
                markdown(budget),
                "",
                "Banks are distinct target/date/seed/family fits within the split. "
                "Rows summed over banks are repeated fitting inputs, not unique dataset rows. "
                "Stored concurrent task durations are not elapsed wall time, and shared "
                "cache fits must not be counted again across phases. Payload bytes are "
                "computed simulation traffic, not a measured network transfer.",
                "",
            ]
    lines += [
        "## Literature screening and closest verified reports",
        "",
        "Search counts retain blocked/unknown source counts rather than inventing them. "
        "The bounded review is not an exhaustive systematic search.",
        "",
        "```json",
        (ROOT / "lit_review/screening_counts.json").read_text(encoding="utf-8").strip(),
        "```",
        "",
        (ROOT / "lit_review/novelty_matrix.md").read_text(encoding="utf-8"),
        "",
        "Logged dated queries and hit counts: " + evidence_link(ROOT / "lit_review/query_log.csv"),
        "",
        "Screening decisions: " + evidence_link(ROOT / "lit_review/screening_log.csv"),
        "",
        "Full-text extraction: " + evidence_link(ROOT / "lit_review/extraction.csv"),
        "",
        "Allowed claim sentences and limits: " + evidence_link(ROOT / "lit_review/claims_final.md"),
        "",
        "## Interpretation limits and author actions",
        "",
        "The comparator EIA forecast can use later information. Observed weather and DF-in "
        "cells are timing diagnostics. Effects compare separately validation-tuned pipelines "
        "on common rows, not a randomized intervention. BA bootstrap does not eliminate "
        "regional dependence. Forecast archive LastModified is not an ingestion SLA; actual "
        "historical demand vintages are unavailable. Donor budgets differ, and the hybrid "
        "control must be considered before attributing gains specifically to federation.",
        "",
        "No formal privacy guarantee, measured network/economic benefit, novel optimizer, "
        "unconditional priority claim or general state-of-the-art claim is supported. "
        "Computed model payloads are not metered network traffic. Cached donor fit times "
        "must be deduplicated by model/input identity before summing across phases.",
        "",
        "Full-history validation-selected training steps and budgets: "
        + evidence_link(ROOT / "outputs/leakage/tables/training_budgets.csv"),
        "",
        "The original three-dataset CNN/GRU manuscript is a different experiment. Its "
        "Table 4/5 run provenance and Random Forest SHAP attribution remain author queries; "
        "these hourly experiments cannot authenticate those reported values.",
        "",
        "Final authors/order/affiliations, venue, benchmark name, source-licence sign-off, "
        "Zenodo account/DOI reservation and repository-owner public-release consent remain "
        "author actions. No push, public upload or publication is implied.",
        "",
        "## Local commits since preregistration draft",
        "",
        "```text",
        subprocess.check_output(
            ["git", "log", "--format=%H %s", "--name-only", "99f2370..HEAD"], cwd=ROOT, text=True
        ).strip(),
        "```",
        "",
    ]
    (args.output / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    figures(tables, figdir)
    manuscript(tables, args.output)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "prereg_sha256": file_sha256(prereg),
                "figures": 6,
                "visual_qa": "PENDING",
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
