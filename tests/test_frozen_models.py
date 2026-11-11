import numpy as np
import pandas as pd
import pytest

from safegrid.evaluation.frozen_models import predict_frozen
from safegrid.federated.scaling import ResidualScaler
from safegrid.models.fed_residual_mlp import FedResidualMLP


def test_frozen_neural_predictions_do_not_depend_on_scoring_truth():
    rows = pd.DataFrame(
        {
            "ba_id": ["A", "B", "A"],
            "x": [1.0, 2.0, 3.0],
            "base": [10.0, 20.0, 30.0],
            "demand": [100.0, 200.0, 300.0],
        }
    )
    model = FedResidualMLP(1, hidden=(2,), device="cpu")
    parameters = [np.zeros_like(p) for p in model.get_parameters()]
    artifact = {
        "kind": "neural",
        "features": ["x"],
        "base": "base",
        "hidden": [2],
        "parameters": {ba: parameters for ba in ["A", "B"]},
        "scalers": {ba: ResidualScaler.identity(1) for ba in ["A", "B"]},
    }
    first = predict_frozen(artifact, rows)
    second = predict_frozen(artifact, rows.assign(demand=np.nan))
    np.testing.assert_array_equal(first, [10.0, 20.0, 30.0])
    np.testing.assert_array_equal(first, second)
    with pytest.raises(ValueError, match="Nonfinite"):
        predict_frozen(artifact, rows.assign(x=np.nan))


def test_frozen_prediction_refuses_missing_ba_weights():
    rows = pd.DataFrame({"ba_id": ["UNKNOWN"], "x": [1.0]})
    with pytest.raises(KeyError):
        predict_frozen({"kind": "tree", "features": ["x"], "arm": "local_lgbm", "models": {}}, rows)
