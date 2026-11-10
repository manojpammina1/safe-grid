import json
import shutil
from pathlib import Path

from scripts import tune_fl_hparams as tuner


def test_tuner_selects_each_arm_by_its_validation_median(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    shutil.copytree(root / "configs" / "experiments", tmp_path / "configs" / "experiments")
    monkeypatch.setattr(tuner, "ROOT", tmp_path)
    monkeypatch.setattr(tuner, "CANDIDATES", [
        {"lr": 0.001, "local_epochs": 1, "num_rounds": 1, "label": "slow"},
        {"lr": 0.01, "local_epochs": 1, "num_rounds": 1, "label": "fast"},
    ])

    def validation_only(cfg, root, *, include_test):
        assert not include_test
        return None, object(), []

    def metrics(nmae):
        return {
            "per_ba": {ba: {"nmae": value} for ba, value in zip("ABC", [0, nmae, 1])},
            "pooled": {"mae": 1 - nmae},
        }

    def evaluate(clients, result, *, split):
        assert split == "val"
        return metrics(result)

    def federated(cfg, clients, *, evaluation_split):
        assert evaluation_split == "val"
        if cfg.fl.strategy == "fedavg":
            return {"val": metrics(cfg.fl.lr)}
        return {"val": metrics(0.5 - cfg.fl.lr + abs(cfg.fl.ditto_lambda - 0.1))}

    monkeypatch.setattr(tuner, "_prepare_fl_data", validation_only)
    monkeypatch.setattr(tuner, "run_local_baselines", lambda _, train_cfg, **kw: train_cfg.lr)
    monkeypatch.setattr(tuner, "run_centralized_mlp", lambda _, train_cfg, **kw: 1 - train_cfg.lr)
    monkeypatch.setattr(tuner, "evaluate_clients", evaluate)
    monkeypatch.setattr(tuner, "run_fl_simulation", federated)
    assert tuner.main() == 0

    best = json.loads(
        (tmp_path / "outputs" / "fl_hparam_tune" / "grid_results.json").read_text()
    )["best"]
    assert {arm: row["label"] for arm, row in best.items()} == {
        "local": "slow", "centralized": "fast", "fedavg": "slow", "ditto": "fast",
    }
    assert best["ditto"]["ditto_lambda"] == 0.1
