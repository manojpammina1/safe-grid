"""Phase 5 — client-side gradient/weight compression for FL communication."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from safegrid.models.fed_residual_mlp import parameter_bytes

INDEX_BYTES = 4  # int32 index per nonzero (wire estimate)


@dataclass
class CompressionConfig:
    """Client upload compression before server aggregation."""

    enabled: bool = False

    method: str = "none"  # none | magnitude | topk | quantize

    prune_ratio: float = 0.1  # magnitude: fraction of values zeroed (smallest |w|)

    topk_fraction: float = 0.1  # topk: keep largest |local - global| coords

    quantize_bits: int = 8

    seed: int = 0


def build_compression_config(cfg: Any) -> CompressionConfig:
    """Build from Hydra ``compression`` group."""

    block = cfg.get("compression") if hasattr(cfg, "get") else None

    if not block:
        return CompressionConfig(enabled=False)

    method = str(block.get("method", "none")).lower()

    enabled = bool(block.get("enabled", method not in ("none", "")))

    return CompressionConfig(
        enabled=enabled and method not in ("none", ""),
        method=method,
        prune_ratio=float(block.get("prune_ratio", 0.1)),
        topk_fraction=float(block.get("topk_fraction", 0.1)),
        quantize_bits=int(block.get("quantize_bits", 8)),
        seed=int(getattr(cfg.experiment, "seed", 0) if hasattr(cfg, "experiment") else 0),
    )


def parse_method_spec(spec: str) -> CompressionConfig:
    """Parse sweep token ``magnitude:0.1``, ``topk:0.25``, ``quantize:8``, ``none``."""

    spec = spec.strip().lower()

    if spec in ("none", "dense", ""):
        return CompressionConfig(enabled=False, method="none")

    if ":" in spec:
        method, val = spec.split(":", 1)

        method = method.strip()

        val_f = float(val)

        if method == "magnitude":
            return CompressionConfig(enabled=True, method="magnitude", prune_ratio=val_f)

        if method == "topk":
            return CompressionConfig(enabled=True, method="topk", topk_fraction=val_f)

        if method == "quantize":
            return CompressionConfig(enabled=True, method="quantize", quantize_bits=int(val_f))

    if spec.startswith("magnitude"):
        return CompressionConfig(enabled=True, method="magnitude", prune_ratio=0.1)

    if spec.startswith("topk"):
        return CompressionConfig(enabled=True, method="topk", topk_fraction=0.1)

    if spec.startswith("quantize"):
        return CompressionConfig(enabled=True, method="quantize", quantize_bits=8)

    raise ValueError(f"Unknown compression spec: {spec}")


def magnitude_prune(params: list[np.ndarray], ratio: float) -> list[np.ndarray]:
    """Zero the smallest ``ratio`` fraction of values by magnitude (global threshold)."""

    if ratio <= 0:
        return [p.copy() for p in params]

    flat = np.concatenate([p.ravel() for p in params])

    thr = float(np.quantile(np.abs(flat), min(1.0, max(0.0, ratio))))

    return [np.where(np.abs(p) >= thr, p, 0.0).astype(p.dtype, copy=False) for p in params]


def topk_mask_update(
    local: list[np.ndarray],
    global_params: list[np.ndarray],
    fraction: float,
) -> list[np.ndarray]:
    """Keep top ``fraction`` of coordinates by |local - global|; zero the rest."""

    if fraction >= 1.0:
        return [p.copy() for p in local]

    deltas = [loc - glob for loc, glob in zip(local, global_params, strict=True)]

    flat = np.concatenate([d.ravel() for d in deltas])

    k = max(1, int(np.ceil(fraction * flat.size)))

    if k >= flat.size:
        return [p.copy() for p in local]

    thresh = float(np.partition(np.abs(flat), -k)[-k])

    out: list[np.ndarray] = []

    for loc, glob in zip(local, global_params, strict=True):
        delta = loc - glob

        mask = np.abs(delta) >= thresh

        out.append(np.where(mask, loc, glob).astype(loc.dtype, copy=False))

    return out


def quantize_parameters(
    params: list[np.ndarray],
    bits: int = 8,
) -> tuple[list[np.ndarray], list[dict[str, float]]]:
    """Symmetric linear quantize per layer; returns dequantized params + scales."""

    if bits >= 32:
        return [p.copy() for p in params], [{"scale": 1.0, "zero": 0.0} for _ in params]

    qmax = (1 << (bits - 1)) - 1

    dequant: list[np.ndarray] = []

    meta: list[dict[str, float]] = []

    for p in params:
        pmin, pmax = float(p.min()), float(p.max())

        scale = (pmax - pmin) / (2 * qmax) if pmax > pmin else 1.0

        zero = (pmin + pmax) / 2.0

        q = np.clip(np.round((p - zero) / scale), -qmax, qmax).astype(np.int8)

        dequant.append((q.astype(np.float32) * scale + zero).astype(p.dtype, copy=False))

        meta.append({"scale": scale, "zero": zero, "quantized_nbytes": float(q.nbytes)})

    return dequant, meta


def sparse_payload_bytes(params: list[np.ndarray]) -> int:
    """Estimate upload bytes: value + index per nonzero."""

    total = 0

    for p in params:
        nnz = int(np.count_nonzero(p))

        total += nnz * (p.dtype.itemsize + INDEX_BYTES)

    return total


def quantize_payload_bytes(params: list[np.ndarray], bits: int = 8) -> int:
    """Quantized payload + per-layer scale/zero (2 float32 each)."""

    nbytes = sum(p.size * max(1, bits // 8) for p in params)

    nbytes += len(params) * 8  # scale + zero metadata

    return int(nbytes)


def topk_payload_bytes(
    local: list[np.ndarray],
    global_params: list[np.ndarray],
    fraction: float,
) -> int:
    """Sparse delta upload: top ``fraction`` coords of |local - global| (value + index)."""
    deltas = [loc - glob for loc, glob in zip(local, global_params, strict=True)]
    flat = np.concatenate([d.ravel() for d in deltas])
    k = max(1, int(np.ceil(fraction * flat.size)))
    k = min(k, flat.size)
    return int(k * (4 + INDEX_BYTES))


def upload_payload_bytes(
    params: list[np.ndarray],
    compression: CompressionConfig,
    *,
    global_params: list[np.ndarray] | None = None,
) -> int:
    """Bytes on wire for one client upload."""
    if not compression.enabled or compression.method == "none":
        return parameter_bytes(params)
    if compression.method == "magnitude":
        return sparse_payload_bytes(params)
    if compression.method == "topk":
        if global_params is None:
            return sparse_payload_bytes(params)
        return topk_payload_bytes(params, global_params, compression.topk_fraction)

    if compression.method == "quantize":
        return quantize_payload_bytes(params, compression.quantize_bits)

    return parameter_bytes(params)


def fraction_nonzero(params: list[np.ndarray]) -> float:

    total = sum(p.size for p in params)

    if total == 0:
        return 1.0

    nnz = sum(int(np.count_nonzero(p)) for p in params)

    return float(nnz / total)


def compress_client_upload(
    local_params: list[np.ndarray],
    global_params: list[np.ndarray],
    compression: CompressionConfig,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Apply client-side compression; return dense params for aggregation + comm stats."""

    dense = [p.copy() for p in local_params]

    if not compression.enabled or compression.method == "none":
        dense_bytes = parameter_bytes(dense)

        return dense, {
            "compression_method": "none",
            "bytes_upload": dense_bytes,
            "bytes_upload_dense": dense_bytes,
            "fraction_nonzero": 1.0,
        }

    if compression.method == "magnitude":
        out = magnitude_prune(dense, compression.prune_ratio)

    elif compression.method == "topk":
        out = topk_mask_update(dense, global_params, compression.topk_fraction)

    elif compression.method == "quantize":
        out, qmeta = quantize_parameters(dense, compression.quantize_bits)

        upload_b = quantize_payload_bytes(dense, compression.quantize_bits)

        return out, {
            "compression_method": "quantize",
            "quantize_bits": compression.quantize_bits,
            "bytes_upload": upload_b,
            "bytes_upload_dense": parameter_bytes(dense),
            "fraction_nonzero": 1.0,
            "quantize_layers": qmeta,
        }

    else:
        raise ValueError(f"Unknown compression method: {compression.method}")

    upload_b = upload_payload_bytes(out, compression, global_params=global_params)

    return out, {
        "compression_method": compression.method,
        "prune_ratio": compression.prune_ratio if compression.method == "magnitude" else None,
        "topk_fraction": compression.topk_fraction if compression.method == "topk" else None,
        "bytes_upload": upload_b,
        "bytes_upload_dense": parameter_bytes(dense),
        "fraction_nonzero": fraction_nonzero(out),
    }


def round_comm_bytes_compressed(
    parameters: list[np.ndarray],
    n_clients_sampled: int,
    *,
    upload_bytes_per_client: int,
    dense_parameter_bytes: int | None = None,
) -> dict[str, int | float]:
    """Downlink dense; uplink uses compressed payload estimate."""

    dense = dense_parameter_bytes or parameter_bytes(parameters)

    bytes_down = dense * n_clients_sampled

    bytes_up = upload_bytes_per_client * n_clients_sampled

    saved = 100.0 * (1.0 - bytes_up / bytes_down) if bytes_down > 0 else 0.0

    return {
        "parameter_bytes": dense,
        "bytes_down_per_round": bytes_down,
        "bytes_up_per_round": bytes_up,
        "bytes_up_dense_per_round": dense * n_clients_sampled,
        "comm_savings_pct": round(saved, 2),
    }
