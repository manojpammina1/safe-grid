"""Paired cold-start ratios with choices fixed before holdout access."""

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from safegrid.evaluation.cluster_stats import ba_bootstrap, holm


def cold_start_ratios(metrics: pd.DataFrame, cold: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Average seeds, form ratios per date, then average dates within each BA."""
    fold = metrics.groupby(["ba_id", "k", "onboarding", "arm"]).nmae.mean().unstack("arm")
    local = cold["local_best"]
    records, summaries = [], []
    for k in cold["k_days"]:
        chosen = cold["choices_by_k"][str(k)]
        values = fold.xs(k, level="k")
        ratios = {
            "TG": values[local] / values.pool_ft,
            "FC": values.fed_ft / values.pool_ft,
            "PE": values.fed_ft / values[chosen["best_personalized"]],
            "NFB": values[local] / values[chosen["best_federated"]],
        }
        paired = {name: value.groupby(level="ba_id").mean() for name, value in ratios.items()}
        for ba in paired["NFB"].index:
            records.append(
                {
                    "ba_id": ba,
                    "k": k,
                    "local_best": local,
                    **chosen,
                    **{name: float(v.loc[ba]) for name, v in paired.items()},
                }
            )
        for name, value in paired.items():
            summaries.append(
                {
                    "k": k,
                    "quantity": name,
                    **ba_bootstrap(value),
                    "harm_share": float(
                        (value > 1.02).mean() if name == "FC" else (value < 0.98).mean()
                    ),
                }
            )
        for arm in values.columns:
            ratio = (values[arm] / values[local]).groupby(level="ba_id").mean()
            summaries.append(
                {
                    "k": k,
                    "quantity": f"{arm}/local_best",
                    **ba_bootstrap(ratio),
                    "harm_share": float((ratio > 1.02).mean()),
                }
            )
    return pd.DataFrame(records), pd.DataFrame(summaries)


def signed_pvalue(values, *, alternative: str) -> float:
    data = np.asarray(values, dtype=float)
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite registered paired hypothesis values")
    return 1.0 if np.all(data == 0) else float(wilcoxon(data, alternative=alternative).pvalue)


def registered_hypotheses(
    full_primary: pd.DataFrame, cold_metrics: pd.DataFrame, ratios: pd.DataFrame, protocol: dict
) -> pd.DataFrame:
    """All four tests and practical criteria are fixed in the approved protocol."""
    rows = []
    table = full_primary.pivot(index="ba_id", columns="arm", values="nmae")
    value = table.ditto / table[protocol["leakage"]["full_history_local_best"]]
    interval = ba_bootstrap(value)
    harmed = int((value > 1).sum())
    rule = protocol["hypotheses"]["H1"]
    rows.append(
        {
            "hypothesis": "H1",
            **interval,
            "harmed_bas": harmed,
            "p_raw": signed_pvalue(np.log(value), alternative="less"),
            "practical_pass": interval["median"] <= rule["median_max"]
            and interval["ci_upper"] < rule["upper_ci_below"]
            and harmed <= rule["any_error_harm_max_BAs"],
        }
    )
    rule = protocol["hypotheses"]["H2_at_30_and_90"]
    for k in [30, 90]:
        value = ratios.loc[ratios.k == k].set_index("ba_id").NFB
        interval = ba_bootstrap(value)
        harmed = int((value < 0.98).sum())
        rows.append(
            {
                "hypothesis": f"H2@{k}",
                **interval,
                "harmed_bas": harmed,
                "p_raw": signed_pvalue(np.log(value), alternative="greater"),
                "practical_pass": interval["median"] >= rule["median_min"]
                and interval["ci_lower"] > rule["lower_ci_above"]
                and harmed <= rule["gain_harm_max_BAs"],
            }
        )
    fold = cold_metrics.groupby(["ba_id", "k", "onboarding", "arm"]).nmae.mean().unstack("arm")
    value = (fold.fed_ft / fold.pool_ft).groupby(level="ba_id").mean()
    interval = ba_bootstrap(value)
    rule = protocol["hypotheses"]["H3"]
    rows.append(
        {
            "hypothesis": "H3",
            **interval,
            "p_raw": signed_pvalue(np.log(value / 1.05), alternative="less"),
            "practical_pass": interval["median"] <= rule["median_max"]
            and interval["ci_upper"] < rule["upper_ci_below"],
        }
    )
    adjusted = holm([row["p_raw"] for row in rows])
    for row, p in zip(rows, adjusted, strict=True):
        row.update(p_holm=float(p), confirmatory_pass=bool(row["practical_pass"] and p < 0.05))
    return pd.DataFrame(rows)
