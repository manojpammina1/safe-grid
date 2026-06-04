"""N-HiTS smoke baseline (neuralforecast + GPU when available)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from safegrid.config.logging_config import get_logger
from safegrid.models.base import BaseForecaster

logger = get_logger("models.nhits")


class NHITSSmokeForecaster(BaseForecaster):
    """Small N-HiTS on a subset of BAs for Phase 2 GPU smoke tests."""

    name = "nhits_smoke"

    def __init__(
        self,
        max_bas: int = 3,
        input_size: int = 168,
        h: int = 24,
        max_steps: int = 50,
        random_state: int = 0,
    ):
        self.max_bas = max_bas
        self.input_size = input_size
        self.h = h
        self.max_steps = max_steps
        self.random_state = random_state
        self._nf = None
        self._bas: list[str] = []
        self._last_y: dict[str, float] = {}

    def _to_panel(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "unique_id": X["ba_id"].astype(str),
                "ds": pd.to_datetime(X["timestamp"]),
                "y": y.to_numpy(dtype=float),
            }
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "NHITSSmokeForecaster":
        try:
            from neuralforecast import NeuralForecast
            from neuralforecast.models import NHITS
        except ImportError as exc:
            raise ImportError(
                'NHITS requires neuralforecast. Install: pip install -e ".[ml]"'
            ) from exc

        panel = self._to_panel(X, y)
        counts = panel.groupby("unique_id").size()
        self._bas = counts.nlargest(self.max_bas).index.tolist()
        panel = panel[panel["unique_id"].isin(self._bas)]
        for ba in self._bas:
            self._last_y[ba] = float(panel.loc[panel["unique_id"] == ba, "y"].iloc[-1])

        try:
            import torch

            accel = "gpu" if torch.cuda.is_available() else "cpu"
        except ImportError:
            accel = "cpu"

        model = NHITS(
            h=self.h,
            input_size=min(self.input_size, 168),
            max_steps=self.max_steps,
            random_seed=self.random_state,
            accelerator=accel,
            devices=1,
        )
        self._nf = NeuralForecast(models=[model], freq="h")
        self._train_panel = panel
        logger.info(
            "NHITS smoke fit: %s BAs, max_steps=%s, accelerator=%s",
            len(self._bas),
            self.max_steps,
            accel,
        )
        self._nf.fit(df=panel)
        return self

    def fit_frame(self, train_df: pd.DataFrame, target_col: str = "demand") -> "NHITSSmokeForecaster":
        feats = [c for c in train_df.columns if c not in (target_col, "timestamp", "ba_id")]
        X = train_df[feats + ["ba_id", "timestamp"]]
        return self.fit(X, train_df[target_col])

    def predict_frame(self, df: pd.DataFrame, target_col: str = "demand") -> np.ndarray:
        feats = [c for c in df.columns if c not in (target_col, "timestamp", "ba_id")]
        return self.predict(df[feats + ["ba_id", "timestamp"]])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self._nf is None:
            raise RuntimeError("Model not fitted")
        out = np.empty(len(X), dtype=float)
        ba_vals = X["ba_id"].astype(str).values
        for ba in np.unique(ba_vals):
            out[ba_vals == ba] = self._last_y.get(str(ba), 0.0)

        futr = pd.DataFrame(
            {
                "unique_id": X["ba_id"].astype(str),
                "ds": pd.to_datetime(X["timestamp"]),
            }
        )
        futr = futr[futr["unique_id"].isin(self._bas)]
        if futr.empty:
            return out
        try:
            fc = self._nf.predict(futr_df=futr)
            col = [c for c in fc.columns if c not in ("unique_id", "ds")][-1]
            lookup = {
                (str(r.unique_id), pd.Timestamp(r.ds)): float(r[col])
                for r in fc.itertuples()
            }
            ts_col = pd.to_datetime(X["timestamp"])
            for i in range(len(X)):
                key = (str(ba_vals[i]), pd.Timestamp(ts_col.iloc[i]))
                if key in lookup:
                    out[i] = lookup[key]
        except Exception as exc:
            logger.warning("NHITS predict fallback to last-y: %s", exc)
        return out
