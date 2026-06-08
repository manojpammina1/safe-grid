"""Chronos zero-shot baseline (Hugging Face / amazon/chronos)."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from safegrid.config.forecast_task import get_forecast_task
from safegrid.config.logging_config import format_duration, get_logger, log_progress_eta
from safegrid.evaluation.day_ahead import (
    RolloutHistoryCache,
    iter_day_ahead_blocks,
    merge_day_ahead_predictions,
)
from safegrid.models.base import BaseForecaster

logger = get_logger("models.chronos")

DEFAULT_MODEL_ID = "amazon/chronos-t5-small"


class ChronosZeroShotForecaster(BaseForecaster):
    """Zero-shot day-ahead (h=24) demand forecast per BA — univariate, no exog."""

    name = "chronos_zero_shot"
    fit_on_train_val = True

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        context_length: int = 512,
        num_samples: int = 10,
        batch_size: int = 8,
    ):
        self.model_id = model_id
        self.context_length = context_length
        self.num_samples = num_samples
        self.batch_size = batch_size
        self._history: dict[str, np.ndarray] = {}
        self._rollout_context: pd.DataFrame | None = None
        self._pipeline = None
        self._horizon = get_forecast_task().horizon_hours

    def set_rollout_context(self, history_df: pd.DataFrame) -> None:
        self._rollout_context = history_df.copy()

    def _load_pipeline(self):
        if self._pipeline is not None:
            return self._pipeline
        try:
            from chronos import ChronosPipeline
        except ImportError as exc:
            raise ImportError(
                'Chronos requires chronos-forecasting. Install: pip install -e ".[ml]"'
            ) from exc

        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        self._pipeline = ChronosPipeline.from_pretrained(
            self.model_id,
            device_map=device,
            dtype=dtype,
        )
        logger.info("Chronos loaded: %s on %s (h=%s)", self.model_id, device, self._horizon)
        return self._pipeline

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ChronosZeroShotForecaster":
        df = X.copy()
        df["demand"] = y.to_numpy(dtype=float)
        return self.fit_frame(df, target_col="demand")

    def fit_frame(self, train_df: pd.DataFrame, target_col: str = "demand") -> "ChronosZeroShotForecaster":
        self._history = {}
        for ba, g in train_df.groupby("ba_id"):
            g = g.sort_values("timestamp")
            self._history[str(ba)] = g[target_col].to_numpy(dtype=float)
        logger.info(
            "Chronos context stored for %s BAs (day-ahead h=%s, univariate — no exog)",
            len(self._history),
            self._horizon,
        )
        return self

    def predict_frame(self, df: pd.DataFrame, target_col: str = "demand") -> np.ndarray:
        del target_col
        return self.predict(df[["ba_id", "timestamp"]])

    def _predict_horizon(self, context: np.ndarray) -> np.ndarray:
        import torch

        pipeline = self._load_pipeline()
        ctx = context.astype(float)
        ctx_t = torch.tensor(ctx[-self.context_length :], dtype=torch.float32)
        forecast = pipeline.predict(
            ctx_t,
            prediction_length=self._horizon,
            num_samples=self.num_samples,
        )
        if forecast.ndim == 3:
            chunk_pred = forecast.median(dim=1).values.squeeze(-1)
        elif forecast.ndim == 2:
            chunk_pred = forecast.median(dim=0).values
        else:
            chunk_pred = forecast
        return chunk_pred.detach().cpu().numpy().astype(float).ravel()[: self._horizon]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self._rollout_context is None:
            raise RuntimeError("Chronos requires set_rollout_context() before predict")

        test_df = X.copy()
        test_df["timestamp"] = pd.to_datetime(test_df["timestamp"])
        history_cache = RolloutHistoryCache(self._rollout_context, test_df)
        blocks = iter_day_ahead_blocks(test_df)
        preds_by_index: dict[object, float] = {}
        ba_groups = list(test_df.groupby("ba_id", sort=False))
        seed = getattr(self, "_log_seed", 0)
        logger.info(
            "Chronos predict START seed=%s | bas=%s | day_blocks=%s",
            seed,
            len(ba_groups),
            len(blocks),
        )
        t_predict = time.perf_counter()

        for ba_idx, (ba, g) in enumerate(ba_groups, start=1):
            ba_key = str(ba)
            fallback = float(self._history.get(ba_key, np.array([0.0]))[-1])

            for block in blocks:
                block_idx = g.index.intersection(block.index)
                if block_idx.empty:
                    continue
                n_block = len(block_idx)
                if n_block > self._horizon:
                    logger.warning(
                        "Chronos: block length %s > horizon %s for BA %s",
                        n_block,
                        self._horizon,
                        ba_key,
                    )

                try:
                    hist = history_cache.history_through(ba_key, block.origin)
                    if hist.empty:
                        for idx in block_idx:
                            preds_by_index[idx] = fallback
                        continue

                    y_hist = hist["demand"].to_numpy(dtype=float)
                    day_pred = self._predict_horizon(y_hist)
                    for j, idx in enumerate(block_idx):
                        preds_by_index[idx] = float(
                            day_pred[j] if j < len(day_pred) else day_pred[-1]
                        )
                except Exception as exc:
                    logger.warning("Chronos day-ahead fallback BA %s: %s", ba_key, exc)
                    for idx in block_idx:
                        preds_by_index[idx] = fallback

            log_progress_eta(
                logger,
                ba_idx,
                len(ba_groups),
                f"seed={seed} BA={ba_key}",
                elapsed_sec=time.perf_counter() - t_predict,
            )

        logger.info(
            "Chronos predict DONE seed=%s | wall=%s",
            seed,
            format_duration(time.perf_counter() - t_predict),
        )
        return merge_day_ahead_predictions(test_df, preds_by_index, fallback=0.0)
