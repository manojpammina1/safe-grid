"""Rebuild paired research analyses using independently rescored predictions.

The registered ratio/test definitions are vendored as pure functions in registered.py.
No training package, fitted model or research output directory is imported.
"""

import numpy as np
import pandas as pd
import yaml

from .registered import cold_start_ratios, registered_hypotheses
from .statistics import ba_bootstrap


def compare_table(benchmark, path, actual, keys, columns):
    expected = pd.read_csv(benchmark.path(path)).set_index(keys).sort_index()
    actual = actual.set_index(keys).sort_index()
    if not actual.index.equals(expected.index):
        raise ValueError(f"Reproduced analysis coverage differs: {path}")
    np.testing.assert_allclose(
        actual[columns].to_numpy(dtype=float),
        expected[columns].to_numpy(dtype=float),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
        err_msg=f"Analysis mismatch: {path}",
    )
    return {"path": path, "rows": len(actual), "columns_verified": columns}


def leakage_tables(frame, arms):
    metrics = ["nmae", "mae", "mase", "daily_peak_mae", "peak_timing_error_h"]
    per_ba = frame.groupby(["cell", "arm", "screen", "ba_id"])[metrics].mean().reset_index()
    ladder, claims, effects = [], [], []
    for (cell, arm, screen), part in per_ba.groupby(["cell", "arm", "screen"]):
        reference = per_ba.loc[
            (per_ba.cell == cell) & (per_ba.arm == "local_lgbm") & (per_ba.screen == screen)
        ].set_index("ba_id")
        ratio = part.set_index("ba_id").nmae / reference.nmae
        ladder.append(
            {
                "cell": cell,
                "arm": arm,
                "screen": screen,
                **ba_bootstrap(part.nmae),
                "harm_share_vs_local_lgbm": float((ratio > 1).mean()),
                "harm_share_gt2pct_vs_local_lgbm": float((ratio > 1.02).mean()),
                "median_mase": float(part.mase.median()),
                "median_daily_peak_mae": float(part.daily_peak_mae.median()),
                "median_peak_timing_error_h": float(part.peak_timing_error_h.median()),
            }
        )
    for (cell, arm, seed, screen), part in frame.groupby(["cell", "arm", "seed", "screen"]):
        reference = frame.loc[
            (frame.cell == cell) & (frame.arm == "eia_df") & (frame.screen == screen)
        ].set_index("ba_id")
        ratio = part.set_index("ba_id").mae / reference.mae
        # The same scoring rows are used by every arm in each cell.
        pooled = (part.mae * part.n).sum() / part.n.sum()
        pooled_df = (reference.mae * reference.n).sum() / reference.n.sum()
        claims.append(
            {
                "cell": cell,
                "arm": arm,
                "seed": seed,
                "screen": screen,
                "pooled_improvement_pct": 100 * (1 - pooled / pooled_df),
                "median_ba_improvement_pct": 100 * (1 - ratio.median()),
                "bas_beating_df": int((ratio < 1).sum()),
                "n_bas": len(ratio),
            }
        )
    pairs = [(f"DF_{w}", f"dfin_{w}", f"dfout_{w}") for w in ("wobs", "wfcst", "wnone")]
    pairs += [(f"weather_oracle_{df}", f"{df}_wobs", f"{df}_wfcst") for df in ("dfin", "dfout")]
    pairs += [(f"weather_value_{df}", f"{df}_wfcst", f"{df}_wnone") for df in ("dfin", "dfout")]
    pairs += [("lag", "legacy_rowshift", "dfin_wobs")]
    for arm in arms:
        for screen in ["all", "quality_screened"]:
            table = per_ba.loc[(per_ba.arm == arm) & (per_ba.screen == screen)].pivot(
                index="ba_id", columns="cell", values="nmae"
            )
            for label, numerator, denominator in pairs:
                effects.append(
                    {
                        "effect": label,
                        "arm": arm,
                        "screen": screen,
                        **ba_bootstrap(table[numerator] / table[denominator]),
                    }
                )
    return per_ba, pd.DataFrame(ladder), pd.DataFrame(effects), pd.DataFrame(claims)


def reproduce_analyses(benchmark, full, cold):
    protocol = yaml.safe_load(benchmark.path("preregistration.yaml").read_text())
    verified = []
    for split in full:
        folder = f"analysis/{split}"
        frame = pd.concat(full[split], ignore_index=True)
        per_ba, ladder, effects, claims = leakage_tables(frame, protocol["leakage"]["arms"])
        for name, actual, keys, columns in [
            (
                "per_ba_seed.csv",
                frame,
                ["cell", "arm", "screen", "ba_id", "seed"],
                ["nmae", "mae", "mase", "daily_peak_mae", "peak_timing_error_h", "n"],
            ),
            (
                "per_ba.csv",
                per_ba,
                ["cell", "arm", "screen", "ba_id"],
                ["nmae", "mae", "mase", "daily_peak_mae", "peak_timing_error_h"],
            ),
            (
                "leakage_ladder.csv",
                ladder,
                ["cell", "arm", "screen"],
                [
                    "median",
                    "ci_lower",
                    "ci_upper",
                    "harm_share_vs_local_lgbm",
                    "harm_share_gt2pct_vs_local_lgbm",
                    "median_mase",
                    "median_daily_peak_mae",
                    "median_peak_timing_error_h",
                ],
            ),
            (
                "effects.csv",
                effects,
                ["effect", "arm", "screen"],
                ["median", "ci_lower", "ci_upper"],
            ),
            (
                "claim_inflation.csv",
                claims,
                ["cell", "arm", "seed", "screen"],
                ["pooled_improvement_pct", "median_ba_improvement_pct", "bas_beating_df", "n_bas"],
            ),
        ]:
            verified.append(
                compare_table(benchmark, f"{folder}/leakage/{name}", actual, keys, columns)
            )
        detailed = pd.concat(cold[split], ignore_index=True)
        # The secondary hybrid control must not become a primary selected arm.
        core = detailed.loc[detailed.arm != "avg_local_pool"]
        ratios, decomposition = cold_start_ratios(core, protocol["cold_start"])
        for name, actual, keys, columns in [
            ("per_ba_ratios.csv", ratios, ["ba_id", "k"], ["TG", "FC", "PE", "NFB"]),
            (
                "decomposition.csv",
                decomposition,
                ["k", "quantity"],
                ["median", "ci_lower", "ci_upper", "harm_share"],
            ),
        ]:
            verified.append(
                compare_table(benchmark, f"{folder}/cold_start/{name}", actual, keys, columns)
            )
        fold = detailed.groupby(["ba_id", "k", "onboarding", "arm"]).mae.mean().unstack("arm")
        controls = []
        for k in protocol["cold_start"]["k_days"]:
            value = fold.xs(k, level="k")
            quantities = {
                "fed_hybrid/pool_hybrid": value.avg_local_fed / value.avg_local_pool,
                "pool_hybrid/local_best_error": value.avg_local_pool / value.local_lgbm,
                "local_best/pool_hybrid_gain": value.local_lgbm / value.avg_local_pool,
            }
            for quantity, values in quantities.items():
                paired = values.groupby(level="ba_id").mean()
                controls.append(
                    {
                        "k": k,
                        "quantity": quantity,
                        **ba_bootstrap(paired),
                        "harm_share": float(
                            (paired < 0.98).mean()
                            if quantity.endswith("gain")
                            else (paired > 1.02).mean()
                        ),
                    }
                )
        control = pd.DataFrame(controls)
        if split == "val":
            control["quantity"] = control.quantity.replace(
                {
                    "fed_hybrid/pool_hybrid": "fed_hybrid_over_pooled_hybrid",
                    "pool_hybrid/local_best_error": "pooled_hybrid_over_local",
                    "local_best/pool_hybrid_gain": "local_over_pooled_hybrid",
                }
            )
        verified.append(
            compare_table(
                benchmark,
                f"{folder}/cold_start/hybrid_control_summary.csv",
                control,
                ["k", "quantity"],
                ["median", "ci_lower", "ci_upper", "harm_share"],
            )
        )
        if split != "val":
            fold = core.groupby(["ba_id", "k", "onboarding", "arm"]).nmae.mean().unstack("arm")
            secondary = []
            for k in [30, 90]:
                value = (
                    (fold.fed_ft / fold.local_lgbm).xs(k, level="k").groupby(level="ba_id").mean()
                )
                interval = ba_bootstrap(value)
                harmed = int((value > 1).sum())
                secondary.append(
                    {
                        "k": k,
                        **interval,
                        "any_error_harmed_BAs": harmed,
                        "v4_secondary_practical_pass": interval["median"] <= 0.95
                        and interval["ci_upper"] < 1
                        and harmed <= 4,
                    }
                )
            verified.append(
                compare_table(
                    benchmark,
                    f"{folder}/cold_start/v4_original_secondary.csv",
                    pd.DataFrame(secondary),
                    ["k"],
                    [
                        "median",
                        "ci_lower",
                        "ci_upper",
                        "any_error_harmed_BAs",
                        "v4_secondary_practical_pass",
                    ],
                )
            )
            primary = per_ba.loc[
                (per_ba.cell == protocol["leakage"]["primary_cell"]) & (per_ba.screen == "all")
            ]
            hypotheses = registered_hypotheses(primary, core, ratios, protocol)
            verified.append(
                compare_table(
                    benchmark,
                    f"{folder}/cold_start/hypotheses.csv",
                    hypotheses,
                    ["hypothesis"],
                    [
                        "median",
                        "ci_lower",
                        "ci_upper",
                        "p_raw",
                        "p_holm",
                        "practical_pass",
                        "confirmatory_pass",
                    ],
                )
            )
    return verified
