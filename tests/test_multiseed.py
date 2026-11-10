from pathlib import Path

import pytest

from safegrid.evaluation.multiseed import aggregate_metrics
from safegrid.training.trainer import TrainResult


def test_aggregate_metrics_mean_std():
    per_seed = [
        TrainResult(metrics={"mae": 10.0, "rmse": 12.0}, conformal_coverage=0.90, seed=0),
        TrainResult(metrics={"mae": 12.0, "rmse": 14.0}, conformal_coverage=0.88, seed=1),
        TrainResult(metrics={"mae": 11.0, "rmse": 13.0}, conformal_coverage=0.92, seed=2),
        TrainResult(metrics={"mae": 13.0, "rmse": 15.0}, conformal_coverage=0.89, seed=3),
        TrainResult(metrics={"mae": 9.0, "rmse": 11.0}, conformal_coverage=0.91, seed=4),
    ]
    summary = aggregate_metrics(per_seed)
    assert summary["mae"]["n_seeds"] == 5
    assert summary["mae"]["mean"] == pytest.approx(11.0)
    assert summary["mae"]["std"] > 0
    assert summary["conformal_coverage"]["mean"] == pytest.approx(0.90, abs=0.01)


def test_phase0_sample_1mo_multiseed_integration(tmp_path):
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    from scripts.run_experiment import run_experiment

    root = Path(__file__).resolve().parents[1]
    GlobalHydra.instance().clear()
    with initialize_config_dir(
        config_dir=str(root / "configs" / "experiments"), version_base=None
    ):
        cfg = compose(
            config_name="phase0_sample_1mo_multiseed",
            overrides=["experiment.seeds=[0,1,2]", "tracking.enabled=false"],
        )
    out_dir = tmp_path / "run"
    cfg.output_dir = str(out_dir)
    cfg.data.output_path = str(tmp_path / "sample_1mo.parquet")
    payload = run_experiment(cfg)
    assert len(payload["per_seed"]) == 3
    assert "mae" in payload["summary"]
    assert payload["summary"]["mae"]["n_seeds"] == 3

    assert (out_dir / "metrics_multiseed.json").is_file()
    assert (out_dir / "run_manifest.json").is_file()
