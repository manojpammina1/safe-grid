"""Batched inference for frozen per-BA residual MLPs, without changing weights."""

from __future__ import annotations

import time

import numpy as np
import torch


def batched_neural_predict(artifact, frame, device="cuda"):
    """Batch all BAs through their own weights and train-fit scalers.

    The ordering and float32 residual reconstruction match predict_frozen.
    Demand labels are neither required nor accessed by this function.
    """
    start = time.perf_counter()
    if artifact["kind"] != "neural":
        raise ValueError("Frozen neural artifact required")
    frame = frame.reset_index(drop=True)
    bas = sorted(frame.ba_id.unique())
    features = artifact["features"]
    groups = [np.flatnonzero(frame.ba_id.to_numpy() == ba) for ba in bas]
    maximum = max(map(len, groups))
    x = np.zeros((len(bas), maximum, len(features)), dtype=np.float32)
    base = np.zeros((len(bas), maximum), dtype=np.float32)
    for i, (ba, indices) in enumerate(zip(bas, groups, strict=True)):
        rows = frame.iloc[indices]
        raw = rows[features].to_numpy(dtype=np.float32)
        if not np.isfinite(raw).all():
            raise ValueError("Nonfinite registered input")
        x[i, : len(indices)] = artifact["scalers"][ba].norm_x(raw)
        base[i, : len(indices)] = rows[artifact["base"]].to_numpy(dtype=np.float32)
    parameters = [
        torch.as_tensor(np.stack([artifact["parameters"][ba][i] for ba in bas]), device=device)
        for i in range(len(artifact["parameters"][bas[0]]))
    ]
    values = torch.as_tensor(x, device=device)
    base_tensor = torch.as_tensor(base, device=device)
    mean = torch.tensor(
        [artifact["scalers"][ba].resid_mean for ba in bas], dtype=torch.float32, device=device
    )[:, None]
    std = torch.tensor(
        [artifact["scalers"][ba].resid_std for ba in bas], dtype=torch.float32, device=device
    )[:, None]
    cuda = torch.device(device).type == "cuda"
    if cuda:
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
    with torch.inference_mode():
        for i in range(0, len(parameters), 2):
            values = torch.bmm(values, parameters[i].transpose(1, 2)) + parameters[i + 1][:, None]
            if i + 2 < len(parameters):
                values = torch.relu(values)
        output = base_tensor + (values.squeeze(-1) * std + mean)
    if cuda:
        end.record()
        torch.cuda.synchronize()
        kernel_seconds = begin.elapsed_time(end) / 1000
    else:
        kernel_seconds = None
    output = output.cpu().numpy()
    predictions = np.empty(len(frame), dtype=np.float32)
    for i, indices in enumerate(groups):
        predictions[indices] = output[i, : len(indices)]
    return predictions, {
        "rows": len(frame),
        "bas": len(bas),
        "padded_rows_per_ba": maximum,
        "wall_seconds": time.perf_counter() - start,
        "cuda_kernel_seconds": kernel_seconds,
    }
