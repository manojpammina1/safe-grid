"""N-HiTS baselines (neuralforecast + GPU when available)."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from safegrid.config.forecast_task import get_forecast_task, resolve_exog_feature_cols
from safegrid.config.logging_config import format_duration, get_logger, log_progress_eta
from safegrid.evaluation.day_ahead import (
    DayAheadBlock,
    RolloutHistoryCache,
    iter_day_ahead_blocks,
    merge_day_ahead_predictions,
)
from safegrid.models.base import BaseForecaster

logger = get_logger("models.nhits")

DEFAULT_HORIZON = 24


class NHITSForecaster(BaseForecaster):
    """N-HiTS day-ahead forecaster — one NeuralForecast model per BA, rolling h=24."""

    name = "nhits"
    fit_on_train_val = True

    def __init__(
        self,
        max_bas: int | None = None,
        input_size: int = 168,
        h: int = DEFAULT_HORIZON,
        max_steps: int = 500,
        rolling_max_steps: int = 50,
        rolling_refit: bool = True,
        random_state: int = 0,
    ):
        self.max_bas = max_bas
        self.input_size = input_size
        self.h = h
        self.max_steps = max_steps
        self.rolling_max_steps = rolling_max_steps
        self.rolling_refit = rolling_refit
        self.random_state = random_state
        self._models: dict[str, object] = {}
        self._bas: list[str] = []
        self._exog_cols: list[str] = []
        self._rollout_context: pd.DataFrame | None = None
        self._last_y: dict[str, float] = {}

    def set_rollout_context(self, history_df: pd.DataFrame) -> None:
        self._rollout_context = history_df.copy()

    def _to_panel(
        self,
        df: pd.DataFrame,
        y: pd.Series | None = None,
        *,
        exog_cols: list[str] | None = None,
    ) -> pd.DataFrame:
        exog_cols = exog_cols or self._exog_cols
        panel = pd.DataFrame(
            {
                "unique_id": df["ba_id"].astype(str),
                "ds": pd.to_datetime(df["timestamp"]),
            }
        )
        if y is not None:
            panel["y"] = y.to_numpy(dtype=float)
        elif "demand" in df.columns:
            panel["y"] = df["demand"].to_numpy(dtype=float)
        for col in exog_cols:
            if col in df.columns:
                panel[col] = df[col].to_numpy(dtype=float)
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

    def _fit_nf_ba(self, ba: str, panel: pd.DataFrame, *, max_steps: int) -> object:
        from neuralforecast import NeuralForecast
        from neuralforecast.models import NHITS

        try:
            import torch

            accel = "gpu" if torch.cuda.is_available() else "cpu"
        except ImportError:
            accel = "cpu"

        exog = self._exog_cols
        model = NHITS(
            h=self.h,
            input_size=min(self.input_size, 168),
            max_steps=max_steps,
            random_seed=self.random_state,
            accelerator=accel,
            devices=1,
            futr_exog_list=exog if exog else None,
            hist_exog_list=exog if exog else None,
        )
        nf = NeuralForecast(models=[model], freq="h")
        nf.fit(df=panel)
        return nf

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "NHITSForecaster":
        try:
            from neuralforecast.models import NHITS  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                'NHITS requires neuralforecast. Install: pip install -e ".[ml]"'
            ) from exc

        self._exog_cols = resolve_exog_feature_cols(X.columns)
        panel = self._select_bas(self._to_panel(X, y))
        self._models = {}
        for ba in self._bas:
            train_ba = panel[panel["unique_id"] == ba].copy()
            self._models[ba] = self._fit_nf_ba(ba, train_ba, max_steps=self.max_steps)

        logger.info(
            "NHITS fit: %s BAs, h=%s, exog=%s, max_steps=%s, rolling_refit=%s",
            len(self._bas),
            self.h,
            len(self._exog_cols),
            self.max_steps,
            self.rolling_refit,
        )
        return self

    def fit_frame(self, train_df: pd.DataFrame, target_col: str = "demand") -> "NHITSForecaster":
        keep = ["ba_id", "timestamp", target_col] + resolve_exog_feature_cols(train_df.columns)
        keep = list(dict.fromkeys(c for c in keep if c in train_df.columns))
        return self.fit(train_df[keep], train_df[target_col])

    def predict_frame(self, df: pd.DataFrame, target_col: str = "demand") -> np.ndarray:
        if target_col in df.columns:
            cols = ["ba_id", "timestamp", target_col] + [
                c for c in self._exog_cols if c in df.columns
            ]
        else:
            cols = ["ba_id", "timestamp"] + [c for c in self._exog_cols if c in df.columns]
        return self.predict(df[cols])

    def _predict_ba_cross_validation(
        self,
        ba: str,
        test_df: pd.DataFrame,
    ) -> dict[object, float]:
        """Rolling day-ahead via NeuralForecast cross_validation (fair, no daily refit)."""
        if self._rollout_context is None:
            raise RuntimeError("NHITS requires set_rollout_context()")

        ba_key = str(ba)
        ba_test = test_df[test_df["ba_id"].astype(str) == ba_key].sort_values("timestamp")
        if ba_test.empty:
            return {}

        hist = self._rollout_context[self._rollout_context["ba_id"].astype(str) == ba_key]
        test_masked = ba_test.copy()
        if "demand" in test_masked.columns:
            test_masked["demand"] = np.nan
        full = pd.concat([hist, test_masked], ignore_index=True)
        panel = self._to_panel(full, exog_cols=self._exog_cols)
        # Restore y on test rows for CV sizing only (panel y is NaN on test — no leak)
        if "demand" in ba_test.columns:
            panel.loc[panel.index[-len(ba_test) :], "y"] = np.nan
        n_days = len(iter_day_ahead_blocks(ba_test))
        test_size = len(ba_test)

        nf = self._models.get(ba_key)
        if nf is None or n_days == 0:
            return {}

        cv = nf.cross_validation(
            df=panel,
            n_windows=None,
            step_size=24,
            h=self.h,
            refit=False,
            test_size=test_size,
        )
        cv_ba = cv[cv["unique_id"].astype(str) == ba_key].copy()
        cv_ba["ds"] = pd.to_datetime(cv_ba["ds"])
        pred_col = [c for c in cv_ba.columns if c not in ("unique_id", "ds")][-1]
        lookup = cv_ba.set_index("ds")[pred_col]

        out: dict[object, float] = {}
        for idx, ts in zip(ba_test.index, pd.to_datetime(ba_test["timestamp"]), strict=False):
            val = lookup.get(ts)
            if val is not None and not pd.isna(val):
                out[idx] = float(val)
        return out

    def _predict_block(
        self,
        ba: str,
        block: DayAheadBlock,
        test_df: pd.DataFrame,
        *,
        history_cache: RolloutHistoryCache,
    ) -> dict[object, float]:
        if self._rollout_context is None:
            raise RuntimeError("NHITS rolling predict requires set_rollout_context()")

        hist = history_cache.history_through(ba, block.origin)
        if hist.empty:
            return {}

        hist_panel = self._to_panel(hist, exog_cols=self._exog_cols)
        block_rows = test_df.loc[block.index].copy()
        block_rows["ba_id"] = str(ba)

        nf = self._models.get(str(ba))
        if nf is None:
            return {}

        if self.rolling_refit:
            nf = self._fit_nf_ba(str(ba), hist_panel, max_steps=self.rolling_max_steps)

        exog_part = self._to_panel(block_rows, exog_cols=self._exog_cols)
        exog_part = exog_part.drop(columns=["y"], errors="ignore")
        try:
            futr_df = nf.make_future_dataframe(h=self.h, df=hist_panel)
            merge_cols = ["unique_id", "ds"] + [c for c in self._exog_cols if c in exog_part.columns]
            futr_df = futr_df.drop(
                columns=[c for c in self._exog_cols if c in futr_df.columns], errors="ignore"
            )
            futr_df = futr_df.merge(exog_part[merge_cols], on=["unique_id", "ds"], how="left")
            for col in self._exog_cols:
                if col in futr_df.columns:
                    futr_df[col] = futr_df.groupby("unique_id")[col].ffill().bfill().fillna(0.0)
            missing = nf.get_missing_future(futr_df)
            if len(missing) > 0:
                raise ValueError(f"futr_df missing {len(missing)} id-time pairs")
        except Exception:
            futr_df = exog_part

        fc = nf.predict(futr_df=futr_df)
        fc_ba = fc[fc["unique_id"].astype(str) == str(ba)].copy()
        fc_ba["ds"] = pd.to_datetime(fc_ba["ds"])
        pred_col = [c for c in fc_ba.columns if c not in ("unique_id", "ds")][-1]
        lookup = fc_ba.set_index("ds")[pred_col]

        out: dict[object, float] = {}
        for idx, ts in zip(block.index, pd.to_datetime(block_rows["timestamp"]), strict=False):
            val = lookup.get(ts)
            if val is not None and not pd.isna(val):
                out[idx] = float(val)
        return out

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self._models:
            raise RuntimeError("Model not fitted")
        if self._rollout_context is None:
            raise RuntimeError("NHITS requires set_rollout_context() before predict")

        test_df = X.copy()
        test_df["timestamp"] = pd.to_datetime(test_df["timestamp"])
        history_cache = RolloutHistoryCache(self._rollout_context, test_df)
        blocks = iter_day_ahead_blocks(test_df)
        preds_by_index: dict[object, float] = {}
        seed = getattr(self, "_log_seed", self.random_state)
        n_bas = len(self._bas)
        logger.info(
            "NHITS predict START seed=%s | bas=%s | day_blocks=%s",
            seed,
            n_bas,
            len(blocks),
        )
        t_predict = time.perf_counter()

        for ba_idx, ba in enumerate(self._bas, start=1):
            ba_mask = test_df["ba_id"].astype(str) == ba
            ba_test = test_df.loc[ba_mask]
            if ba_test.empty:
                continue
            fallback = self._last_y.get(ba, 0.0)
            try:
                for block in blocks:
                    block_idx = ba_test.index.intersection(block.index)
                    if block_idx.empty:
                        continue
                    sub_block = DayAheadBlock(
                        origin=block.origin,
                        forecast_day=block.forecast_day,
                        index=block_idx,
                    )
                    preds_by_index.update(
                        self._predict_block(
                            ba,
                            sub_block,
                            test_df,
                            history_cache=history_cache,
                        )
                    )
            except Exception as exc:
                logger.warning("NHITS predict fallback BA %s: %s", ba, exc)
                for idx in ba_test.index:
                    preds_by_index.setdefault(idx, fallback)

            log_progress_eta(
                logger,
                ba_idx,
                n_bas,
                f"seed={seed} BA={ba}",
                elapsed_sec=time.perf_counter() - t_predict,
            )

        logger.info(
            "NHITS predict DONE seed=%s | wall=%s",
            seed,
            format_duration(time.perf_counter() - t_predict),
        )
        return merge_day_ahead_predictions(
            test_df,
            preds_by_index,
            fallback=0.0,
        )


class NHITSSmokeForecaster(NHITSForecaster):
    """Small N-HiTS on a subset of BAs for Phase 2 GPU smoke tests."""

    name = "nhits_smoke"

    def __init__(self, random_state: int = 0):
        super().__init__(
            max_bas=3,
            max_steps=50,
            rolling_max_steps=10,
            rolling_refit=False,
            h=24,
            random_state=random_state,
        )
