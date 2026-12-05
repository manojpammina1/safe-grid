import copy

import numpy as np
import pytest

pytest.importorskip("cryptography")
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from safegrid.pilot.dissertation_controls import (
    ACTIONS,
    FEATURES,
    action_bank,
    asymmetric_loss,
    bootstrap,
    evidence_features,
    structured_actions,
)
from safegrid.pilot.provenance_control import envelope, receipt_experiment, verify


def test_crypto_replay_cannot_authenticate_physical_truth():
    results = {r["case"]: r["result"] for r in receipt_experiment()}
    assert results == {
        "clean": "OK",
        "tampered_bytes": "payload_hash",
        "compromised_source_signed_false_value": "OK",
        "forged_receiver": "invalid_signature_or_record",
        "rollback_current": "rollback_current_role",
        "declared_cached_fallback": "OK",
        "late": "late_receipt",
    }


def test_receipt_binds_version_and_clock_order():
    p, r = Ed25519PrivateKey.generate(), Ed25519PrivateKey.generate()
    kwargs = dict(
        version=2,
        issued="2026-12-04T12:00:00Z",
        producer_key=p,
        receiver_key=r,
        received="2026-12-04T13:00:00Z",
    )
    original = envelope(b"x", **kwargs)
    tampered = copy.deepcopy(original)
    tampered["metadata"]["version"] = 200
    assert verify(b"x", tampered, p.public_key(), r.public_key(), "2026-12-05T00:00:00Z", 1) != "OK"
    future = envelope(b"x", **{**kwargs, "received": "2026-12-04T11:00:00Z"})
    assert (
        verify(b"x", future, p.public_key(), r.public_key(), "2026-12-05T00:00:00Z", 1)
        == "issued_after_receipt"
    )


def test_deadline_features_do_not_accept_realized_labels():
    t = np.arange(24.0)
    bank = action_bank(t + 1, t, t + 2)
    feature = evidence_features(t + 2, t, t, bank, 1000, True, True, True, [0, 1, 0, 1])
    assert len(feature) == len(FEATURES)
    assert not any(s in " ".join(FEATURES) for s in ["actual", "target", "attack", "scenario"])
    # Same legitimate observations yield identical actions whatever the hidden cause.
    x = np.vstack([feature, feature])
    assert structured_actions(x, 0.9, 0.001).tolist() == [1, 1]


def test_all_weather_unavailable_fallbacks_are_identical():
    none = np.ones(24) * 40
    bank = action_bank(np.ones(24) * 10, np.ones(24) * 20, none, False, False)
    assert np.all(bank == none)


def test_asymmetric_loss_quantile_and_robust_action():
    assert asymmetric_loss([10, 10], [8, 13]).tolist() == [10, 3]
    bank = action_bank(np.ones(24) * 10, np.ones(24) * 20, np.ones(24) * 30)
    # Equal worst loss to either endpoint under 5:1 penalty.
    r = bank[ACTIONS.index("robust"), 0]
    assert r - 10 == pytest.approx(5 * (30 - r))


def test_block_bootstrap_keeps_calendar_clusters_together():
    ci = bootstrap(np.ones(20) * 2.5, [f"2025-01-{d:02}" for d in range(1, 11)] * 2, 5, 100)
    assert ci["blocks"] == 2
    assert ci["lo"] == ci["hi"] == 2.5


def test_frozen_input_hash_guard_rejects_changed_content(tmp_path):
    import hashlib

    from safegrid.pilot.research_inputs import require_sha256

    path = tmp_path / "artifact.bin"
    path.write_bytes(b"frozen")
    digest = hashlib.sha256(b"frozen").hexdigest()
    assert require_sha256(path, digest) == digest
    path.write_bytes(b"modified")
    with pytest.raises(ValueError, match="Frozen input hash mismatch"):
        require_sha256(path, digest)


def test_future_targets_are_rejected_from_date_projection_before_values_load(tmp_path, monkeypatch):
    import pandas as pd

    from safegrid.pilot.research_inputs import check_exploratory_calendar

    path = tmp_path / "future.parquet"
    pd.DataFrame({"local_day": ["2027-01-01"], "demand": [999.0]}).to_parquet(path, index=False)
    original = pd.read_parquet
    columns_seen = []

    def audited_read(*args, **kwargs):
        columns_seen.append(kwargs.get("columns"))
        if kwargs.get("columns") != ["local_day"]:
            pytest.fail("Future target column was opened")
        return original(*args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", audited_read)
    with pytest.raises(PermissionError, match="remain sealed"):
        check_exploratory_calendar(path)
    assert columns_seen == [["local_day"]]


def test_refinement_selects_planning_quality_never_evaluation_outcome():
    from safegrid.pilot.scheduling_refinement import select_planning_incumbent

    old = {
        "planned": {"has_solution": True, "objective": 100.0, "lower_bound": 90.0},
        "realized": {"has_solution": True, "objective": 900.0},
    }
    new = {
        "planned": {"has_solution": True, "objective": 102.0, "lower_bound": 99.0},
        "realized": {"has_solution": True, "objective": 1.0},
    }
    chosen = select_planning_incumbent(old, new)
    assert chosen["realized"]["objective"] == 900.0
    assert chosen["planned"]["gap_fraction"] == pytest.approx(0.01)
    new["planned"]["objective"] = 99.5
    new["realized"]["objective"] = 1000.0
    chosen = select_planning_incumbent(old, new)
    assert chosen["realized"]["objective"] == 1000.0


def test_temperature_attack_updates_both_degree_hour_branches():
    import pandas as pd

    from safegrid.features.weather import hdh_cdh

    temperature = pd.Series([65 - 3.6, 65, 65 + 3.6])
    heating, cooling = hdh_cdh(temperature)
    np.testing.assert_allclose(heating, [3.6, 0, 0], atol=1e-12)
    np.testing.assert_allclose(cooling, [0, 0, 3.6], atol=1e-12)


def test_batched_neural_inference_preserves_ba_scaling_order_and_needs_no_target():
    import pandas as pd
    import torch

    from safegrid.evaluation.frozen_models import predict_frozen
    from safegrid.federated.scaling import ResidualScaler
    from safegrid.models.fed_residual_mlp import FedResidualMLP
    from safegrid.pilot.gpu_control import batched_neural_predict

    torch.manual_seed(19)
    models = {ba: FedResidualMLP(2, hidden=(3, 2), device="cpu") for ba in ["A", "B"]}
    scaler = ResidualScaler(
        feat_mean=np.array([1.0, 4.0], dtype=np.float32),
        feat_std=np.array([2.0, 3.0], dtype=np.float32),
        resid_mean=2.3,
        resid_std=8.1,
    )
    artifact = {
        "kind": "neural",
        "features": ["x", "base"],
        "base": "base",
        "hidden": [3, 2],
        "parameters": {ba: model.get_parameters() for ba, model in models.items()},
        "scalers": {"A": scaler, "B": ResidualScaler.identity(2)},
    }
    rows = pd.DataFrame(
        {"ba_id": ["B", "A", "A", "B", "A"], "x": [2.0, 4.0, 6.0, 8.0, 9.0], "base": [10.0] * 5}
    )
    expected = predict_frozen(artifact, rows)
    observed, timing = batched_neural_predict(artifact, rows, device="cpu")
    np.testing.assert_allclose(observed, expected, atol=1e-5)
    assert timing["rows"] == 5 and timing["bas"] == 2
    assert timing["cuda_kernel_seconds"] is None


def test_input_quality_trace_joins_raw_end_hour_to_cohort_interval_start(tmp_path, monkeypatch):
    import zipfile

    import pandas as pd

    from scripts import dissertation_input_quality as quality

    monkeypatch.setattr(quality, "ROOT", tmp_path)
    path = tmp_path / "source.zip"
    row = pd.DataFrame(
        {
            "Balancing Authority": ["TVA"],
            "UTC Time at End of Hour": ["12/18/2024 3:00:00 PM"],
            "Demand (MW)": [9971121],
            "Demand (MW) (Adjusted)": [15000],
            "Demand (MW) (Imputed)": [15000],
        }
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("eia930-2024half2-balance.csv", row.to_csv(index=False))
    records, _ = quality.source_rows((path, {("TVA", pd.Timestamp("2024-12-18T14:00:00Z"))}))
    assert len(records) == 1
    assert records[0]["raw_demand_mw"] == 9971121
    assert records[0]["adjusted_demand_mw"] == 15000


def test_small_commitment_problem_has_known_cost_and_causal_recourse():
    """Independent analytical case: startup10 + 4h minimum output5 at 2/MWh."""
    import json
    from pathlib import Path

    pytest.importorskip("pyomo")
    pytest.importorskip("highspy")
    from safegrid.pilot import scheduling_control as sc

    root = Path(__file__).resolve().parents[1]
    cfg = json.loads((root / "configs/dissertation_pre_meeting_v1.json").read_text())["uc"]
    sc.initialize(root / "benchmark/pglib_uc_reference", cfg)
    sc._STATE["case"] = {
        "time_periods": 4,
        "demand": [5] * 4,
        "reserves": [0] * 4,
        "renewable_generators": {},
        "thermal_generators": {
            "test": {
                "must_run": 0,
                "power_output_minimum": 5.0,
                "power_output_maximum": 10.0,
                "ramp_up_limit": 10.0,
                "ramp_down_limit": 10.0,
                "ramp_startup_limit": 10.0,
                "ramp_shutdown_limit": 10.0,
                "time_up_minimum": 2,
                "time_down_minimum": 1,
                "power_output_t0": 0.0,
                "unit_on_t0": 0,
                "time_down_t0": 10,
                "time_up_t0": 0,
                "startup": [{"lag": 1, "cost": 10.0}],
                "piecewise_production": [{"mw": 5.0, "cost": 10.0}, {"mw": 10.0, "cost": 20.0}],
            }
        },
    }
    result = sc.schedule_job({"key": "test", "forecast": [5.0] * 4, "actual": [7.0] * 4})
    assert result["planned"]["objective"] == pytest.approx(50.0)
    assert result["realized"]["objective"] == pytest.approx(66.0)
    assert result["realized"]["shed_mwh"] == 0
    assert result["realized"]["max_constraint_violation"] < 1e-6
