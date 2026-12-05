import numpy as np
import pandas as pd

from benchmark.scorer.safegrid_bench.analysis import leakage_tables
from benchmark.scorer.safegrid_bench.statistics import ba_bootstrap, holm


def test_standalone_leakage_claims_keep_pooled_and_operator_weighting_distinct():
    records = []
    cells = [f"{df}_{w}" for df in ["dfin", "dfout"] for w in ["wobs", "wfcst", "wnone"]] + [
        "legacy_rowshift"
    ]
    for cell in cells:
        for screen in ["all", "quality_screened"]:
            for arm in ["local_lgbm", "eia_df"]:
                for ba, n, baseline, model in [("A", 1, 1, 0.5), ("B", 9, 10, 12)]:
                    mae = baseline if arm == "eia_df" else model
                    records.append(
                        {
                            "cell": cell,
                            "screen": screen,
                            "arm": arm,
                            "seed": 0,
                            "ba_id": ba,
                            "n": n,
                            "mae": mae,
                            "nmae": mae / 100,
                            "mase": mae,
                            "daily_peak_mae": mae,
                            "peak_timing_error_h": 0,
                        }
                    )
    _, ladder, effects, claims = leakage_tables(pd.DataFrame(records), ["local_lgbm"])
    row = claims.loc[
        (claims.cell == "dfout_wfcst") & (claims.arm == "local_lgbm") & (claims.screen == "all")
    ].iloc[0]
    assert np.isclose(row.pooled_improvement_pct, 100 * (1 - 108.5 / 91))
    assert np.isclose(row.median_ba_improvement_pct, 15)
    assert row.bas_beating_df == 1
    assert effects["median"].eq(1).all()
    assert ladder.loc[ladder.arm == "local_lgbm", "harm_share_vs_local_lgbm"].eq(0).all()


def test_standalone_statistics_resample_bas_and_preserve_holm_order():
    assert ba_bootstrap([2, 2, 2])["ci_lower"] == 2
    assert ba_bootstrap([2, 2, 2])["ci_upper"] == 2
    np.testing.assert_allclose(holm([0.04, 0.001, 0.03]), [0.06, 0.003, 0.06])
