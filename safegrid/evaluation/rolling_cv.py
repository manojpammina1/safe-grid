"""Rolling-origin CV benchmark runner (Phase 2)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from safegrid.config.logging_config import get_logger, log_progress, log_step
from safegrid.evaluation.cv import rolling_origin_cv
from safegrid.evaluation.metrics import mae, rmse
from safegrid.training.seeds import set_seed

logger = get_logger("evaluation.rolling_cv")


def run_rolling_origin_benchmark(
    df: pd.DataFrame,
    model_factory: Callable[[int], Any],
    model_key: str,
    *,
    n_folds: int = 6,
    test_days: int = 30,
    val_days: int = 14,
    seed: int = 0,
    target_col: str = "demand",
) -> dict[str, Any]:
    """Train/evaluate one model per rolling fold; return per-fold and pooled metrics."""
    set_seed(seed)
    folds = rolling_origin_cv(df["timestamp"], n_folds=n_folds, test_days=test_days, val_days=val_days)
    logger.info("Rolling CV: %s folds, model=%s", len(folds), model_key)

    feats = [c for c in df.columns if c not in (target_col, "timestamp", "ba_id")]
    fold_rows: list[dict[str, Any]] = []
    all_y: list[float] = []
    all_p: list[float] = []

    for i, fold in enumerate(folds, start=1):
        log_progress(logger, i, len(folds), f"fold={fold.fold_id} model={model_key}")
        train = df.iloc[fold.train_idx]
        val = df.iloc[fold.val_idx] if len(fold.val_idx) else train.iloc[:0]
        test = df.iloc[fold.test_idx]

        with log_step(logger, "cv_fold", fold=fold.fold_id, model=model_key):
            model = model_factory(seed)
            if hasattr(model, "fit_frame"):
                model.fit_frame(train, target_col=target_col)
                pred = model.predict_frame(test, target_col=target_col)
            else:
                model.fit(train[feats], train[target_col])
                pred = model.predict(test[feats])
            yt = test[target_col].to_numpy()

        fold_mae = mae(yt, pred)
        fold_rows.append(
            {
                "fold_id": fold.fold_id,
                "train_end": str(fold.train_end),
                "test_start": str(fold.test_start),
                "test_end": str(fold.test_end),
                "n_train": len(train),
                "n_test": len(test),
                "mae": fold_mae,
                "rmse": rmse(yt, pred),
            }
        )
        all_y.extend(yt.tolist())
        all_p.extend(pred.tolist())

    import numpy as np

    pooled = {
        "mae": mae(np.array(all_y), np.array(all_p)),
        "rmse": rmse(np.array(all_y), np.array(all_p)),
        "n": len(all_y),
    }
    return {
        "model": model_key,
        "n_folds": len(folds),
        "test_days": test_days,
        "val_days": val_days,
        "folds": fold_rows,
        "pooled": pooled,
    }


def run_rolling_cv_suite(
    df: pd.DataFrame,
    model_factories: dict[str, Callable[[int], Any]],
    out_dir: Path,
    *,
    n_folds: int = 6,
    test_days: int = 30,
    val_days: int = 14,
    seed: int = 0,
    cv_start: str | None = "2023-01-01",
) -> dict[str, Any]:
    """Run multiple models; write summary JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    work = df.copy()
    if cv_start:
        work = work[pd.to_datetime(work["timestamp"]) >= pd.Timestamp(cv_start)].reset_index(drop=True)
    logger.info("Rolling CV suite: %s rows from %s", len(work), cv_start)

    results: dict[str, Any] = {}
    for key, factory in model_factories.items():
        results[key] = run_rolling_origin_benchmark(
            work,
            factory,
            key,
            n_folds=n_folds,
            test_days=test_days,
            val_days=val_days,
            seed=seed,
        )

    path = out_dir / "rolling_cv_summary.json"
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("Wrote %s", path)
    return results
