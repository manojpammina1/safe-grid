"""N-HiTS baselines (neuralforecast + GPU when available)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from safegrid.config.logging_config import get_logger
from safegrid.models.base import BaseForecaster

logger = get_logger("models.nhits")

DEFAULT_HORIZON = 7392


class NHITSForecaster(BaseForecaster):
    """N-HiTS univariate forecaster — one NeuralForecast model per BA."""

    name = "nhits"
    fit_on_train_val = True

    def __init__(
        self,
        max_bas: int | None = None,
        input_size: int = 168,
        h: int = DEFAULT_HORIZON,
        max_steps: int = 500,
        random_state: int = 0,
    ):
        self.max_bas = max_bas
        self.input_size = input_size
        self.h = h
        self.max_steps = max_steps
        self.random_state = random_state
        self._models: dict[str, object] = {}
        self._train_panels: dict[str, pd.DataFrame] = {}
        self._bas: list[str] = []
        self._last_y: dict[str, float] = {}

    def _to_panel(self, df: pd.DataFrame, y: pd.Series | None = None) -> pd.DataFrame:
        panel = pd.DataFrame(
            {
                "unique_id": df["ba_id"].astype(str),
                "ds": pd.to_datetime(df["timestamp"]),
            }
        )
        if y is not None:
            panel["y"] = y.to_numpy(dtype=float)
        return panel

    def _select_bas(self, panel: pd.DataFrame) -> pd.DataFrame:
        counts = panel.groupby("unique_id").size()
        if self.max_bas is None:
            self._bas = [str(x) for x in counts.index.tolist()]
        else:
            self._bas = [str(x) for x in counts.nlargest(self.max_bas).index.tolist()]
        panel = panel[panel["unique_id"].isin(self._bas)].copy()
        panel["unique_id"] = panel["unique_id"].astype(str)
        for ba in self._bas:
            self._last_y[ba] = float(panel.loc[panel["unique_id"] == ba, "y"].iloc[-1])
        return panel

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "NHITSForecaster":
        try:
            from neuralforecast import NeuralForecast
            from neuralforecast.models import NHITS
        except ImportError as exc:
            raise ImportError(
                'NHITS requires neuralforecast. Install: pip install -e ".[ml]"'
            ) from exc

        panel = self._select_bas(self._to_panel(X, y))

        try:
            import torch

            accel = "gpu" if torch.cuda.is_available() else "cpu"
        except ImportError:
            accel = "cpu"

        self._models = {}
        self._train_panels = {}
        for ba in self._bas:
            train_ba = panel[panel["unique_id"] == ba][["unique_id", "ds", "y"]].copy()
            model = NHITS(
                h=self.h,
                input_size=min(self.input_size, 168),
                max_steps=self.max_steps,
                random_seed=self.random_state,
                accelerator=accel,
                devices=1,
            )
            nf = NeuralForecast(models=[model], freq="h")
            nf.fit(df=train_ba)
            self._models[ba] = nf
            self._train_panels[ba] = train_ba

        logger.info(
            "NHITS fit: %s BAs, max_steps=%s, accelerator=%s",
            len(self._bas),
            self.max_steps,
            accel,
        )
        return self

    def fit_frame(self, train_df: pd.DataFrame, target_col: str = "demand") -> "NHITSForecaster":
        feats = [c for c in train_df.columns if c not in (target_col, "timestamp", "ba_id")]
        X = train_df[feats + ["ba_id", "timestamp"]]
        return self.fit(X, train_df[target_col])

    def predict_frame(self, df: pd.DataFrame, target_col: str = "demand") -> np.ndarray:
        cols = ["ba_id", "timestamp"]
        if target_col in df.columns:
            cols.append(target_col)
        feats = [c for c in df.columns if c not in (target_col, "timestamp", "ba_id")]
        return self.predict(df[cols + feats])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self._models:
            raise RuntimeError("Model not fitted")

        out = pd.Series(index=X.index, dtype=float)
        ba_vals = X["ba_id"].astype(str)

        for ba in self._bas:
            mask = ba_vals == ba
            g = X.loc[mask].sort_values("timestamp")
            if g.empty:
                continue

            fallback = self._last_y.get(ba, 0.0)
            out.loc[g.index] = fallback
            nf = self._models.get(ba)
            train_ba = self._train_panels.get(ba)
            if nf is None or train_ba is None:
                continue

            try:
                fc = nf.predict()
                fc_ba = fc[fc["unique_id"].astype(str) == ba].copy()
                fc_ba["ds"] = pd.to_datetime(fc_ba["ds"])
                col = [c for c in fc_ba.columns if c not in ("unique_id", "ds")][-1]
                lookup = fc_ba.set_index("ds")[col]
                ts = pd.to_datetime(g["timestamp"])
                out.loc[g.index] = ts.map(lookup).fillna(fallback).to_numpy(dtype=float)
            except Exception as exc:
                logger.warning("NHITS predict fallback for BA %s: %s", ba, exc)

        return out.to_numpy(dtype=float)


class NHITSSmokeForecaster(NHITSForecaster):
    """Small N-HiTS on a subset of BAs for Phase 2 GPU smoke tests."""

    name = "nhits_smoke"

    def __init__(self, random_state: int = 0):
        super().__init__(max_bas=3, max_steps=50, h=168, random_state=random_state)
