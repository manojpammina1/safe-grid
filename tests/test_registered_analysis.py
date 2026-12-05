import pandas as pd
import pytest

from safegrid.evaluation.registered_analysis import (
    cold_start_ratios,
    registered_hypotheses,
    signed_pvalue,
)
from scripts.score_frozen_cold_start import main


def test_holdout_cold_start_guard_precedes_any_data_access(tmp_path):
    from argparse import Namespace

    with pytest.raises(PermissionError, match="sealed"):
        main(
            Namespace(
                split="H1", prereg=tmp_path / "none", freeze=tmp_path / "none", h1_receipt=None
            )
        )


def test_ratios_use_registered_choices_and_average_dates_after_forming_ratios():
    rows = []
    for day, local, fed in [("2025-01-01", 4.0, 2.0), ("2025-04-01", 1.0, 2.0)]:
        for arm, value in {
            "local_lgbm": local,
            "pool_ft": 2.0,
            "fed_ft": 2.0,
            "fed_prox_ft": 0.1,
            "avg_local_fed": fed,
        }.items():
            for seed in [0, 1, 2]:
                rows.append(
                    {
                        "ba_id": "A",
                        "k": 30,
                        "onboarding": day,
                        "seed": seed,
                        "arm": arm,
                        "nmae": value,
                    }
                )
    cold = {
        "local_best": "local_lgbm",
        "k_days": [30],
        "choices_by_k": {
            "30": {"best_personalized": "fed_prox_ft", "best_federated": "avg_local_fed"}
        },
    }
    ratios, _ = cold_start_ratios(pd.DataFrame(rows), cold)
    # A much better personalized outcome must not replace the frozen hybrid choice.
    assert ratios.best_federated.iloc[0] == "avg_local_fed"
    assert ratios.NFB.iloc[0] == pytest.approx((2.0 + 0.5) / 2)
    assert ratios.PE.iloc[0] == pytest.approx(20.0)
    assert signed_pvalue([0.0, 0.0], alternative="less") == 1.0


def test_all_registered_hypotheses_use_four_test_holm_family_and_practical_rules():
    bas = [f"BA{i}" for i in range(20)]
    full = pd.DataFrame(
        [
            {"ba_id": ba, "arm": arm, "nmae": value}
            for ba in bas
            for arm, value in {"local_lgbm": 1.0, "ditto": 0.9}.items()
        ]
    )
    metrics = pd.DataFrame(
        [
            {"ba_id": ba, "k": k, "onboarding": "toy", "arm": arm, "nmae": value}
            for ba in bas
            for k in [30, 90, 365]
            for arm, value in {"fed_ft": 1.0, "pool_ft": 1.0}.items()
        ]
    )
    ratios = pd.DataFrame([{"ba_id": ba, "k": k, "NFB": 1.1} for ba in bas for k in [30, 90, 365]])
    protocol = {
        "leakage": {"full_history_local_best": "local_lgbm"},
        "hypotheses": {
            "H1": {"median_max": 0.98, "upper_ci_below": 1.0, "any_error_harm_max_BAs": 4},
            "H2_at_30_and_90": {"median_min": 1.05, "lower_ci_above": 1.0, "gain_harm_max_BAs": 4},
            "H3": {"median_max": 1.03, "upper_ci_below": 1.05},
        },
    }
    result = registered_hypotheses(full, metrics, ratios, protocol)
    assert result.hypothesis.tolist() == ["H1", "H2@30", "H2@90", "H3"]
    assert result.confirmatory_pass.all()
    assert (result.p_holm >= result.p_raw).all()
    ratios.loc[(ratios.k == 30) & ratios.ba_id.isin(bas[:5]), "NFB"] = 0.97
    result = registered_hypotheses(full, metrics, ratios, protocol)
    assert not result.loc[result.hypothesis == "H2@30", "practical_pass"].iloc[0]
