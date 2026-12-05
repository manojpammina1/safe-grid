"""Unified daily-resolution loaders for the three smart-grid datasets used in the
federated learning experiment:
    - Victoria (AU) daily electricity demand
    - UCI Household Electric Power Consumption (resampled minute->day)
    - Panama short-term load (Madrigal et al., resampled hour->day)

Each loader returns a pandas.DataFrame with the common schema:
    date           datetime64[ns]
    demand         float   (raw native units; per-client scaling done downstream)
    min_temperature  float (NaN if dataset has no weather)
    max_temperature  float
    rainfall         float
    solar_exposure   float
    school_day       int   (0/1, NaN -> 0 default)
    holiday          int   (0/1, NaN -> 0 default)

Federated experiments use only [demand, calendar, lag, rolling] features so that
schema heterogeneity does not confound the FL convergence study. Weather columns
are returned for the centralized "rich features" study on Victoria only.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path

UNIFIED_COLS = [
    "date", "demand",
    "min_temperature", "max_temperature", "rainfall", "solar_exposure",
    "school_day", "holiday",
]

# Canonical project paths (relative to project root).
DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"
ALIGNED_DIR = DATA_DIR / "aligned"

RAW_PATHS = {
    "Victoria":  RAW_DIR / "victoria_demand.csv",
    "Household": RAW_DIR / "household_power.txt",
    "Panama":    RAW_DIR / "panama_continuous.csv",
}
ALIGNED_PATHS = {
    "Victoria":  ALIGNED_DIR / "victoria_daily.csv",
    "Household": ALIGNED_DIR / "household_daily.csv",
    "Panama":    ALIGNED_DIR / "panama_daily.csv",
}


def load_aligned(name: str) -> pd.DataFrame:
    """Read a pre-aligned daily CSV (fast path). Run align_all() once to produce
    these files; afterwards every notebook re-run skips the slow raw resampling.
    """
    p = ALIGNED_PATHS[name]
    if not p.exists():
        raise FileNotFoundError(
            f"Aligned file missing: {p}. Run align_all() to regenerate.")
    df = pd.read_csv(p, parse_dates=["date"])
    return df


def align_all(overwrite: bool = False) -> dict[str, Path]:
    """Read all three raw datasets, run engineer_unified_features, write to
    data/aligned/. Returns dict of {name: written_path}. Skips files that
    already exist unless overwrite=True."""
    ALIGNED_DIR.mkdir(parents=True, exist_ok=True)
    written = {}
    loaders = {"Victoria": load_victoria,
               "Household": load_household,
               "Panama": load_panama}
    for name, raw_path in RAW_PATHS.items():
        out = ALIGNED_PATHS[name]
        if out.exists() and not overwrite:
            written[name] = out
            continue
        if not raw_path.exists():
            print(f"  [skip] {name}: raw file missing at {raw_path}")
            continue
        df = loaders[name](raw_path)
        eng = engineer_unified_features(df)
        eng.to_csv(out, index=False)
        written[name] = out
        print(f"  wrote {out}  ({len(eng)} rows)")
    return written


def _normalize_calendar_flags(df: pd.DataFrame) -> pd.DataFrame:
    for c in ("school_day", "holiday"):
        if c not in df.columns:
            df[c] = 0
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)
    return df


def load_victoria(path: str | Path) -> pd.DataFrame:
    """Victoria (AU) daily electricity demand. Source schema in complete_dataset.csv."""
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    if df["school_day"].dtype == object:
        df["school_day"] = df["school_day"].map({"Y": 1, "N": 0})
    if df["holiday"].dtype == object:
        df["holiday"] = df["holiday"].map({"Y": 1, "N": 0})
    out = df[["date", "demand",
              "min_temperature", "max_temperature",
              "rainfall", "solar_exposure",
              "school_day", "holiday"]].copy()
    return _normalize_calendar_flags(out)


def load_household(path: str | Path) -> pd.DataFrame:
    """UCI Household Electric Power Consumption.

    Source: minute-level, semicolon-separated, '?' as missing.
    Aggregation: daily sum of Global_active_power converted from kW (per-minute
    average power) to kWh-per-day: sum(kW) / 60. This becomes 'demand'.
    No weather, no school flags, no holidays in this dataset.
    """
    df = pd.read_csv(
        path,
        sep=";",
        na_values=["?"],
        low_memory=False,
    )
    df["datetime"] = pd.to_datetime(
        df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S"
    )
    df = df.dropna(subset=["Global_active_power"])
    df["Global_active_power"] = df["Global_active_power"].astype(float)
    df["date"] = df["datetime"].dt.normalize()
    daily = df.groupby("date", as_index=False)["Global_active_power"].sum()
    # kW averaged per minute × N minutes / 60 = kWh
    daily["demand"] = daily["Global_active_power"] / 60.0
    daily = daily[["date", "demand"]]
    # Weather and calendar flags unavailable in this dataset
    daily["min_temperature"] = np.nan
    daily["max_temperature"] = np.nan
    daily["rainfall"] = np.nan
    daily["solar_exposure"] = np.nan
    daily["school_day"] = 0
    daily["holiday"] = 0
    return _normalize_calendar_flags(daily[UNIFIED_COLS])


def load_panama(path: str | Path) -> pd.DataFrame:
    """Panama STLF dataset (Madrigal et al., 2021), hourly -> daily.

    Expected source columns (continuous dataset.csv):
        datetime           %Y-%m-%d %H:%M:%S
        nat_demand         MW (hourly)
        T2M_toc, T2M_san, T2M_dav   2m air temperature, 3 cities
        QV2M_*             specific humidity
        TQL_*              total liquid water
        W2M_*              wind
        Holiday_ID         categorical
        holiday            0/1
        school             0/1   (sometimes 'school_day')

    Aggregation: daily mean of nat_demand (representative load magnitude),
    daily min/max of T2M (averaged across 3 cities to get a single series),
    daily sum of TQL (proxy for rainfall), daily max QV2M ignored.
    """
    df = pd.read_csv(path)
    # Find datetime column robustly
    dt_col = None
    for c in df.columns:
        if c.lower() in ("datetime", "date_time", "timestamp"):
            dt_col = c
            break
    if dt_col is None and "Date" in df.columns and "Time" in df.columns:
        df["datetime"] = pd.to_datetime(df["Date"] + " " + df["Time"])
        dt_col = "datetime"
    if dt_col is None:
        raise ValueError("Panama loader: could not find datetime column")
    df["datetime"] = pd.to_datetime(df[dt_col])
    df["date"] = df["datetime"].dt.normalize()

    # Demand column
    demand_col = None
    for c in ("nat_demand", "Demand", "load", "demand"):
        if c in df.columns:
            demand_col = c
            break
    if demand_col is None:
        raise ValueError("Panama loader: could not find demand column")

    # Temperature: mean across the 3 cities, then daily min/max
    t_cols = [c for c in df.columns if c.upper().startswith("T2M")]
    if t_cols:
        df["t_avg"] = df[t_cols].mean(axis=1)
    else:
        df["t_avg"] = np.nan

    # Rainfall proxy from total liquid water columns
    tql_cols = [c for c in df.columns if c.upper().startswith("TQL")]
    if tql_cols:
        df["rain_proxy"] = df[tql_cols].mean(axis=1)
    else:
        df["rain_proxy"] = np.nan

    # Holiday + school flags (Panama dataset has these)
    hol_col = next((c for c in df.columns if c.lower() == "holiday"), None)
    sch_col = next((c for c in df.columns
                    if c.lower() in ("school", "school_day")), None)

    agg = {
        demand_col: "mean",      # mean hourly demand -> representative MW
        "t_avg": ["min", "max"],
        "rain_proxy": "sum",
    }
    if hol_col is not None:
        agg[hol_col] = "max"
    if sch_col is not None:
        agg[sch_col] = "max"

    daily = df.groupby("date").agg(agg)
    daily.columns = ["_".join([c for c in col if c]).strip("_") for col in daily.columns]
    daily = daily.reset_index()

    rename = {
        f"{demand_col}_mean" if f"{demand_col}_mean" in daily.columns else demand_col: "demand",
        "t_avg_min": "min_temperature",
        "t_avg_max": "max_temperature",
        "rain_proxy_sum" if "rain_proxy_sum" in daily.columns else "rain_proxy": "rainfall",
    }
    daily = daily.rename(columns=rename)
    if hol_col is not None:
        daily = daily.rename(columns={f"{hol_col}_max": "holiday"})
    if sch_col is not None:
        daily = daily.rename(columns={f"{sch_col}_max": "school_day"})

    daily["solar_exposure"] = np.nan  # not present in Panama dataset
    for c in UNIFIED_COLS:
        if c not in daily.columns:
            daily[c] = np.nan
    daily = daily[UNIFIED_COLS]
    return _normalize_calendar_flags(daily)


def engineer_unified_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calendar/cyclical/lag/rolling features. Operates on the unified schema."""
    d = df.copy().sort_values("date").reset_index(drop=True)
    d["date"] = pd.to_datetime(d["date"])
    d["quarter"] = d["date"].dt.quarter
    d["year"] = d["date"].dt.year
    d["month"] = d["date"].dt.month
    d["weekday"] = d["date"].dt.weekday
    d["weekend"] = (d["weekday"] >= 5).astype(int)
    d["month_sin"] = np.sin(2 * np.pi * d["month"] / 12)
    d["month_cos"] = np.cos(2 * np.pi * d["month"] / 12)
    d["weekday_sin"] = np.sin(2 * np.pi * d["weekday"] / 7)
    d["weekday_cos"] = np.cos(2 * np.pi * d["weekday"] / 7)
    for lag in (1, 2, 3):
        d[f"demand_lag_{lag}"] = d["demand"].shift(lag)
    d["demand_roll_mean_7"] = d["demand"].shift(1).rolling(7, min_periods=1).mean()
    lag_cols = [f"demand_lag_{i}" for i in (1, 2, 3)] + ["demand_roll_mean_7"]
    return d.dropna(subset=lag_cols).reset_index(drop=True)


# Common federated feature set: schema-compatible across all three datasets.
# Excludes weather/RRP so dataset heterogeneity is in demand distribution only.
FED_FEATURES = [
    "school_day", "holiday",
    "quarter", "month", "weekday", "weekend",
    "month_sin", "month_cos", "weekday_sin", "weekday_cos",
    "demand_lag_1", "demand_lag_2", "demand_lag_3",
    "demand_roll_mean_7",
]


def make_sequences_per_client(df: pd.DataFrame, seq_len: int = 48,
                              feature_cols: list[str] | None = None,
                              target_col: str = "demand"):
    """Returns (X, y, scaler) where scaler is a fitted MinMaxScaler on training
    portion only. Caller decides train/val/test split."""
    from sklearn.preprocessing import MinMaxScaler
    feat = feature_cols or FED_FEATURES
    X_list, y_list = [], []
    arr_feat = df[feat].values
    arr_target = df[target_col].values
    for i in range(len(df) - seq_len):
        X_list.append(arr_feat[i:i + seq_len])
        y_list.append(arr_target[i + seq_len])
    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)
    return X, y


def per_client_scale(X_train, y_train, X_val, y_val, X_test, y_test):
    """Scale features and target separately per client. Returns scalers for
    inverse-transforming predictions at evaluation time."""
    from sklearn.preprocessing import MinMaxScaler
    n_feat = X_train.shape[-1]
    seq_len = X_train.shape[1]
    x_scaler = MinMaxScaler()
    x_scaler.fit(X_train.reshape(-1, n_feat))

    def s(X):
        return x_scaler.transform(X.reshape(-1, n_feat)).reshape(X.shape).astype(np.float32)

    y_scaler = MinMaxScaler()
    y_scaler.fit(y_train.reshape(-1, 1))

    def sy(y):
        return y_scaler.transform(y.reshape(-1, 1)).ravel().astype(np.float32)

    return (s(X_train), sy(y_train),
            s(X_val), sy(y_val),
            s(X_test), sy(y_test),
            x_scaler, y_scaler)
