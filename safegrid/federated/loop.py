"""In-process federated rounds (FedAvg / FedProx / Ditto) with correct final global weights."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np

from safegrid.federated.compression import (
    CompressionConfig,
    compress_client_upload,
    round_comm_bytes_compressed,
)
from safegrid.federated.flower_client import LoadForecastClient
from safegrid.federated.metrics_fl import round_comm_bytes
from safegrid.models.fed_residual_mlp import FedResidualMLP, parameter_bytes
from safegrid.privacy.dp_fedavg import (
    DPFedAvgConfig,
    dp_aggregate_updates,
    privacy_metadata,
)


def _summarize_communication(
    global_params: list[np.ndarray],
    n_sample: int,
    rounds_meta: list[dict[str, Any]],
    compressed: bool,
) -> dict[str, int | float]:
    if not compressed:
        return round_comm_bytes(global_params, n_sample)
    uploads = [
        int(r["mean_bytes_upload_per_client"])
        for r in rounds_meta
        if r.get("mean_bytes_upload_per_client")
    ]
    mean_up = int(np.mean(uploads)) if uploads else 0
    total = round_comm_bytes_compressed(
        global_params,
        n_sample,
        upload_bytes_per_client=mean_up,
    )
    total["total_bytes_up"] = int(sum(uploads) * n_sample) if uploads else 0
    total["total_bytes_down"] = int(total["bytes_down_per_round"] * len(rounds_meta))
    return total


def _weighted_average(
    results: list[tuple[list[np.ndarray], int, dict[str, float]]],
) -> list[np.ndarray]:
    if not results:
        raise ValueError("No client results to aggregate")
    weights = np.array([n for _, n, _ in results], dtype=np.float64)
    weights /= weights.sum()
    layers = [r[0] for r in results]
    return [
        sum(w * layer[i] for w, layer in zip(weights, layers, strict=True))
        for i in range(len(layers[0]))
    ]


def run_fl_inprocess(
    clients: dict,
    *,
    strategy: str,
    num_rounds: int,
    hidden: tuple[int, ...],
    device: str,
    fit_config: dict[str, Any],
    fraction_fit: float = 1.0,
    seed: int = 0,
    dp_config: DPFedAvgConfig | None = None,
    compression_config: CompressionConfig | None = None,
    after_round: Callable[[int, list[np.ndarray], dict[str, list[np.ndarray]]], bool] | None = None,
    initial_parameters: list[np.ndarray] | None = None,
    initial_local_params: dict[str, list[np.ndarray]] | None = None,
) -> tuple[list[np.ndarray], dict[str, Any], dict[str, list[np.ndarray] | None]]:
    """Run FL without Ray; returns global parameters and round metadata."""
    rng = np.random.default_rng(seed)
    bas = sorted(clients.keys())
    n_clients = len(bas)
    n_sample = max(1, int(round(n_clients * fraction_fit)))
    if strategy.lower() == "ditto":
        n_sample = n_clients

    template = FedResidualMLP(
        len(next(iter(clients.values())).feature_cols),
        hidden=hidden,
        device=device,
    )
    if initial_parameters is not None:
        template.set_parameters(initial_parameters)
    global_params = [p.copy() for p in template.get_parameters()]
    local_params_by_ba = {
        ba: [p.copy() for p in params] for ba, params in (initial_local_params or {}).items()
    }
    rounds_meta: list[dict[str, Any]] = []
    mode = "ditto" if strategy.lower() == "ditto" else "federated"
    dp = dp_config or DPFedAvgConfig(enabled=False)
    compression = compression_config or CompressionConfig(enabled=False)
    # User-level FL accounting: cohort participation rate per round (not always 1.0).
    sample_rate = min(1.0, n_sample / max(n_clients, 1))
    noise_mult = dp.resolved_noise_multiplier(
        sample_rate=sample_rate,
        num_rounds=num_rounds,
    )
    noise_rng = np.random.default_rng(dp.seed + seed)

    t0 = time.perf_counter()
    for rnd in range(1, num_rounds + 1):
        if n_sample >= n_clients:
            sampled = bas
        else:
            sampled = list(rng.choice(bas, size=n_sample, replace=False))

        results: list[tuple[list[np.ndarray], int, dict[str, float]]] = []
        train_secs: list[float] = []
        upload_bytes_list: list[int] = []

        for ba in sampled:
            client = LoadForecastClient(
                clients[ba],
                hidden=hidden,
                device=device,
                mode=mode,
                local_params=local_params_by_ba.get(ba),
            )
            out, n, metrics = client.fit(global_params, fit_config)
            upload_params, comm_stats = compress_client_upload(out, global_params, compression)
            results.append((upload_params, n, metrics))
            train_secs.append(metrics.get("train_sec", 0.0))
            upload_bytes_list.append(int(comm_stats["bytes_upload"]))
            if mode == "ditto" and client._local_params is not None:
                local_params_by_ba[ba] = client._local_params

        if dp.enabled and noise_mult > 0:
            global_params, noise_stats = dp_aggregate_updates(
                global_params,
                results,
                clip_norm=dp.clip_norm,
                noise_multiplier=noise_mult,
                rng=noise_rng,
            )
        else:
            global_params = _weighted_average(results)
            noise_stats = {"noise_multiplier": 0.0}

        mean_upload = int(np.mean(upload_bytes_list)) if upload_bytes_list else 0
        if compression.enabled:
            comm = round_comm_bytes_compressed(
                global_params,
                len(sampled),
                upload_bytes_per_client=mean_upload,
            )
        else:
            comm = round_comm_bytes(global_params, len(sampled))
        rounds_meta.append(
            {
                "round": rnd,
                "clients_sampled": len(sampled),
                "sampled_bas": sampled,
                "train_sec_mean": float(np.mean(train_secs)) if train_secs else 0.0,
                "train_sec_sum": float(np.sum(train_secs)),
                "compression_method": compression.method if compression.enabled else "none",
                "mean_bytes_upload_per_client": mean_upload,
                **comm,
                **noise_stats,
            }
        )
        if after_round is not None and not after_round(rnd, global_params, local_params_by_ba):
            break

    meta = {
        "strategy": strategy,
        "num_rounds": num_rounds,
        "rounds_completed": len(rounds_meta),
        "fl_total_sec": round(time.perf_counter() - t0, 3),
        "rounds": rounds_meta,
        "communication": _summarize_communication(
            global_params, n_sample, rounds_meta, compression.enabled
        ),
        "compression": {
            "enabled": compression.enabled,
            "method": compression.method,
            "prune_ratio": compression.prune_ratio,
            "topk_fraction": compression.topk_fraction,
            "quantize_bits": compression.quantize_bits,
        },
        "parameter_bytes": parameter_bytes(global_params),
        "privacy": privacy_metadata(
            dp,
            sample_rate=sample_rate,
            num_rounds=num_rounds,
            noise_multiplier=noise_mult,
        ),
    }
    return global_params, meta, local_params_by_ba if mode == "ditto" else None
