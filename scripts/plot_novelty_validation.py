"""Render exportable validation figures from completed LA/CS summary tables."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from safegrid.evaluation.cluster_stats import ba_bootstrap

ROOT = Path(__file__).resolve().parents[1]
ARM_NAMES = {
    "local_lgbm": "Local LightGBM",
    "pooled_lgbm": "Pooled LightGBM",
    "local": "Local MLP",
    "centralized": "Pooled MLP",
    "fedavg": "FedAvg",
    "ditto": "Ditto",
}


def save(fig, path):
    if path.exists():
        raise FileExistsError(f"Retain the prior figure and choose a fresh output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", metadata={"Title": path.stem})
    fig.savefig(path.with_suffix(".png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def leakage_figures(base, out, primary):
    ladder = pd.read_csv(base / "tables/leakage_ladder.csv")
    ladder = ladder[ladder.screen == "all"]
    candidates = ladder[(ladder.cell == primary) & ~ladder.arm.isin(["eia_df", "seasonal_naive"])]
    arm = candidates.sort_values("median").iloc[0].arm
    order = ["dfin_wobs", "dfout_wobs", "dfout_wfcst", "dfout_wnone"]
    rows = ladder[ladder.arm == arm].set_index("cell").loc[order]
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.bar(np.arange(4), 100 * rows["median"], color=["#a65c52", "#bc8766", "#487da3", "#71929b"])
    ax.errorbar(
        np.arange(4),
        100 * rows["median"],
        yerr=100 * np.array([rows["median"] - rows.ci_lower, rows.ci_upper - rows["median"]]),
        fmt="none",
        ecolor="#222222",
        capsize=4,
    )
    ax.set_xticks(
        range(4), ["DF-in\nObserved", "DF-out\nObserved", "DF-out\nForecast", "DF-out\nNo weather"]
    )
    ax.set_ylabel("Median BA nMAE (%)")
    ax.set_title(f"2024 validation leakage ladder - {ARM_NAMES[arm]}")
    ax.grid(axis="y", alpha=0.2)
    fig.text(
        0.02,
        -0.08,
        "Fixed arm selected in the primary cell; 95% BA bootstrap intervals.\n"
        "DF-in and observed weather are availability-oracle diagnostics.",
        fontsize=9,
    )
    save(fig, out / "leakage_waterfall.pdf")
    data = pd.read_csv(base / "tables/per_ba.csv").query("screen == 'all'")
    selected = data[data.arm == arm].pivot(index="ba_id", columns="cell", values="mae")
    reference = data[data.arm == "eia_df"].pivot(index="ba_id", columns="cell", values="mae")
    ratios = selected / reference
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(ratios, cmap="RdBu_r", vmin=0.5, vmax=1.5, aspect="auto")
    ax.set_yticks(range(len(ratios)), ratios.index)
    ax.set_xticks(range(len(ratios.columns)), ratios.columns, rotation=30, ha="right")
    for row in range(len(ratios)):
        for col in range(len(ratios.columns)):
            value = ratios.iloc[row, col]
            ax.text(
                col,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if value < 0.65 or value > 1.35 else "#222222",
            )
    fig.colorbar(
        im, ax=ax, label="Model MAE / EIA forecast MAE (1 = equal)", shrink=0.8, extend="both"
    )
    seed_note = "one seed" if arm.endswith("lgbm") else "mean metric over five seeds"
    ax.set_title(f"2024 validation - {ARM_NAMES[arm]}; {seed_note}")
    fig.text(
        0.02,
        -0.04,
        "DF-in and observed weather are availability-oracle diagnostics.\n"
        "EIA is a late-available reference; color scale clips at 0.5 and 1.5.",
        fontsize=9,
    )
    save(fig, out / "per_ba_ratio_vs_df.pdf")


def cold_start_figures(folder, out):
    data = pd.read_csv(folder / "per_ba_ratios.csv")
    selected_label = (
        "Local + FedAvg hybrid"
        if set(data.best_federated) == {"avg_local_fed"}
        else "Selected federated/hybrid arm"
    )
    rows = []
    for k in (30, 90, 365):
        part = data[data.k == k]
        for name, quantity in ((selected_label, "NFB"), ("Pooled fine-tuning", "TG")):
            ratio = part[quantity]
            rows.append(
                {"k": k, "label": name, **ba_bootstrap(ratio), "harm": float((ratio < 0.98).mean())}
            )
    summaries = pd.DataFrame(rows)
    control_path = folder / "hybrid_control_per_ba.csv"
    if control_path.exists():
        control = pd.read_csv(control_path)
        additions = []
        for k in (30, 90, 365):
            ratio = control.loc[control.k == k, "local_over_pooled_hybrid"]
            additions.append(
                {
                    "k": k,
                    "label": "Local + pooled hybrid",
                    **ba_bootstrap(ratio),
                    "harm": float((ratio < 0.98).mean()),
                }
            )
        summaries = pd.concat([summaries, pd.DataFrame(additions)], ignore_index=True)
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    for label, part in summaries.groupby("label"):
        ax.errorbar(
            part.k,
            part["median"],
            yerr=[part["median"] - part.ci_lower, part.ci_upper - part["median"]],
            marker="o",
            capsize=4,
            label=label,
        )
    ax.axhline(1, color="#555555", linestyle="--", linewidth=1)
    ax.axhline(1.05, color="#999999", linestyle=":", linewidth=1)
    ax.set_xscale("log")
    ax.set_xticks([30, 90, 365], ["30", "90", "365"])
    ax.set_xlabel("Target history (calendar days)")
    ax.set_ylabel("Local-best / transfer nMAE (higher = gain)")
    ax.set_title("2024 validation cold start")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    save(fig, out / "ratio_vs_k.pdf")
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    groups = summaries.label.nunique()
    width = 0.75 / groups
    for index, (label, part) in enumerate(summaries.groupby("label")):
        ax.bar(
            np.arange(3) + (index - (groups - 1) / 2) * width,
            100 * part.harm,
            width=width,
            label=label,
        )
    ax.axhline(20, color="#777777", linestyle=":", label="4 of 20 BAs")
    ax.set_xticks(range(3), ["30", "90", "365"])
    ax.set_ylim(0, 100)
    ax.set_xlabel("Target history (calendar days)")
    ax.set_ylabel("BAs with gain ratio <0.98 (%)")
    ax.set_title("2024 validation harm shares")
    ax.legend(frameon=False)
    save(fig, out / "harm_share.pdf")
    decomposition = pd.read_csv(folder / "decomposition.csv")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for index, name in enumerate(("TG", "FC", "PE", "NFB")):
        part = decomposition[decomposition.quantity == name].sort_values("k")
        positions = np.arange(3) + (index - 1.5) * 0.18
        ax.bar(positions, part["median"], width=0.18, label=name)
        ax.errorbar(
            positions,
            part["median"],
            yerr=[part["median"] - part.ci_lower, part.ci_upper - part["median"]],
            fmt="none",
            ecolor="#333333",
            capsize=2,
        )
    ax.axhline(1, color="#555555", linestyle="--", linewidth=1)
    ax.set_xticks(range(3), ["30 days", "90 days", "365 days"])
    ax.set_ylabel("Median BA ratio with 95% bootstrap CI")
    ax.set_title("2024 validation: transfer, federation and personalization")
    ax.legend(frameon=False, ncol=4)
    fig.text(0.02, -0.03, "TG, PE, NFB: higher is better. FC: lower is better.", fontsize=9)
    save(fig, out / "decomposition_bars.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--leakage", type=Path, default=ROOT / "outputs/leakage")
    parser.add_argument("--cold-start", type=Path, default=ROOT / "outputs/cold_start/val")
    parser.add_argument("--out", type=Path, default=ROOT / "figures")
    parser.add_argument("--primary", default="dfout_wfcst")
    parser.add_argument("--part", choices=["both", "leakage", "cold_start"], default="both")
    args = parser.parse_args()
    plt.rcParams.update(
        {
            "font.size": 10,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.constrained_layout.use": True,
        }
    )
    if args.part in {"both", "leakage"}:
        leakage_figures(args.leakage, args.out, args.primary)
    if args.part in {"both", "cold_start"}:
        cold_start_figures(args.cold_start, args.out)
