import json
from types import SimpleNamespace

from safegrid.federated.validation import NeuralBudget
from scripts import tune_fl_hparams as tuner


def test_tuner_selects_each_arm_by_its_validation_median(tmp_path, monkeypatch):
    monkeypatch.setattr(tuner, "ROOT", tmp_path)
    monkeypatch.setattr(tuner, "CANDIDATES", [
        {"lr": 0.001, "label": "slow"},
        {"lr": 0.01, "label": "fast"},
    ])
    budget = NeuralBudget(
        max_rounds=1, epochs_per_round=2, batch_size=32, lr=0.01, patience=1,
        ditto_lambda=0.1, ditto_personal_epochs=1, hidden=(4,),
    )
    clients = object()
    monkeypatch.setattr(
        tuner,
        "load_validation_cohort",
        lambda *args: (SimpleNamespace(seed=0), None, clients, budget),
    )

    def fit(arm, supplied, candidate, *, seed):
        assert supplied is clients and seed == 0
        assert candidate.max_epochs == budget.max_epochs
        score = candidate.lr
        if arm == "centralized":
            score = 1 - candidate.lr
        if arm == "ditto":
            score = 0.5 - candidate.lr + abs(candidate.ditto_lambda - 0.1)
        return score, {}

    monkeypatch.setattr(tuner, "fit_validation_neural_arm", fit)
    monkeypatch.setattr(tuner, "validation_nmae", lambda score, _: {"A": 0.0, "B": score, "C": 2.0})
    assert tuner.main() == 0

    best = json.loads(
        (tmp_path / "outputs" / "publication" / "eia930-v5-validation-grid.json").read_text()
    )["best"]
    assert {arm: row["label"] for arm, row in best.items()} == {
        "local": "slow", "centralized": "fast", "fedavg": "slow", "ditto": "fast",
    }
    assert best["ditto"]["ditto_lambda"] == 0.1
