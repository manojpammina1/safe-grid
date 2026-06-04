"""Chronos zero-shot baseline (Hugging Face / amazon/chronos)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from safegrid.config.logging_config import get_logger
from safegrid.models.base import BaseForecaster

logger = get_logger("models.chronos")

DEFAULT_MODEL_ID = "amazon/chronos-t5-small"


class ChronosZeroShotForecaster(BaseForecaster):
    """Zero-shot hourly demand forecast per BA using Chronos context windows."""

    name = "chronos_zero_shot"
    fit_on_train_val = True

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        context_length: int = 512,
        num_samples: int = 10,
        batch_size: int = 8,
        max_pred_chunk: int = 256,
    ):
        self.model_id = model_id
        self.context_length = context_length
        self.num_samples = num_samples
        self.batch_size = batch_size
        self.max_pred_chunk = max_pred_chunk
        self._history: dict[str, np.ndarray] = {}
        self._pipeline = None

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
        logger.info("Chronos loaded: %s on %s", self.model_id, device)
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
        logger.info("Chronos context stored for %s BAs", len(self._history))
        return self

    def predict_frame(self, df: pd.DataFrame, target_col: str = "demand") -> np.ndarray:
        del target_col
        return self.predict(df[["ba_id", "timestamp"]])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        import torch

        pipeline = self._load_pipeline()
        out = pd.Series(index=X.index, dtype=float)

        for ba, g in X.groupby("ba_id", sort=False):
            ba_key = str(ba)
            context = self._history.get(ba_key)
            if context is None or len(context) == 0:
                out.loc[g.index] = 0.0
                continue

            try:
                ctx = context.astype(float)
                n_pred = len(g)
                preds: list[float] = []
                offset = 0

                while offset < n_pred:
                    chunk = min(self.max_pred_chunk, n_pred - offset)
                    ctx_t = torch.tensor(ctx[-self.context_length :], dtype=torch.float32)
                    forecast = pipeline.predict(
                        ctx_t,
                        prediction_length=chunk,
                        num_samples=self.num_samples,
                    )
                    if forecast.ndim == 3:
                        chunk_pred = forecast.median(dim=1).values.squeeze(-1)
                    elif forecast.ndim == 2:
                        chunk_pred = forecast.median(dim=0).values
                    else:
                        chunk_pred = forecast
                    chunk_pred = chunk_pred.detach().cpu().numpy().astype(float).ravel()[:chunk]
                    preds.extend(chunk_pred.tolist())
                    ctx = np.concatenate([ctx, chunk_pred])
                    offset += chunk
                out.loc[g.index] = np.asarray(preds[:n_pred], dtype=float)
            except Exception as exc:
                logger.warning("Chronos predict failed for BA %s: %s", ba_key, exc)
                out.loc[g.index] = float(context[-1])

        return out.to_numpy(dtype=float)
