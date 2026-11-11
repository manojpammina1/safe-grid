"""Persist validation-selected models before the approved scoring pass."""

from pathlib import Path

import numpy as np
import pandas as pd

from safegrid.models.fed_residual_mlp import FedResidualMLP


def predict_frozen(artifact: dict, rows: pd.DataFrame) -> np.ndarray:
    """Inference uses only the registered features/base, never evaluation labels."""
    features = artifact["features"]
    if not np.isfinite(rows[features].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite registered scoring inputs")
    values = pd.Series(index=rows.index, dtype=float)
    if artifact["kind"] == "tree":
        if artifact["arm"] == "pooled_lgbm":
            data = rows[features].copy()
            for ba in artifact["bas"]:
                data[f"ba_{ba}"] = (rows.ba_id == ba).astype(float)
            return artifact["models"]["pooled"].predict(data)
        for ba, group in rows.groupby("ba_id", sort=True):
            values.loc[group.index] = artifact["models"][ba].predict(group[features])
    elif artifact["kind"] == "neural":
        for ba, group in rows.groupby("ba_id", sort=True):
            model = FedResidualMLP(len(features), hidden=tuple(artifact["hidden"]), device="cpu")
            model.set_parameters(artifact["parameters"][ba])
            values.loc[group.index] = model.predict_arrays(
                group[features].to_numpy(dtype=np.float32),
                group[artifact["base"]].to_numpy(dtype=np.float32),
                scaler=artifact["scalers"][ba],
            )
    else:
        raise ValueError("Unknown frozen model kind")
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("Incomplete frozen-model scoring coverage")
    return values.to_numpy()


def file_sha256(path: Path) -> str:
    import hashlib

    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_registered_inputs(root: Path, protocol: dict) -> None:
    """Check the approved receipts and frozen source before opening new targets."""
    import hashlib

    for name, expected in protocol["receipts_sha256"].items():
        if file_sha256(root / name) != expected:
            raise ValueError(f"Registered input changed: {name}")
    for name, expected in protocol["source_sha256_lf_normalized"].items():
        actual = hashlib.sha256((root / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if actual != expected:
            raise ValueError(f"Frozen source changed: {name}")
