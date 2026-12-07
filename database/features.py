"""
Feature engineering + windowing on top of DataStore.

Contract
--------
- compute_features(df)      : pure, no lookahead, NaNs during warmup
- compute_target(df, h)     : forward log-return over h days, NaN on tail
- fit_feature_state(store)  : fits standardization on TRAIN rows only
- build_windows_for_range() : for train/test — full windows + labels
- build_replay_window()     : for live — single window from history up to sim_date

Nothing here mutates the DB, and nothing reads past a given date.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .store import DataStore


WARMUP = 60          # rows dropped at the start (SMA50 is the longest indicator)
FEATURE_COLUMNS = [
    "logret_1", "logret_5", "logret_10", "logret_20",
    "vol_5", "vol_20",
    "rsi_14",
    "macd_line", "macd_signal", "macd_hist",
    "atr_14",
    "bb_pos",
    "volume_z",
    "hl_range",
    "close_sma20_rel", "close_sma50_rel",
]


# --------------------------------------------------------------------------- #
#  Pure feature functions
# --------------------------------------------------------------------------- #
def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    raw_close = df["close"].astype(float)
    close     = df["adj_close"].astype(float)        # ← adjusted
    factor    = (close / raw_close).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    high      = df["high"].astype(float) * factor    # ← scale high
    low       = df["low"].astype(float)  * factor    # ← scale low
    volume    = df["volume"].astype(float)           # Yahoo already split-adjusts

    out = pd.DataFrame(index=df.index)

    # returns
    logret1 = np.log(close / close.shift(1))
    out["logret_1"]  = logret1
    out["logret_5"]  = np.log(close / close.shift(5))
    out["logret_10"] = np.log(close / close.shift(10))
    out["logret_20"] = np.log(close / close.shift(20))

    # rolling vol
    out["vol_5"]  = logret1.rolling(5).std()
    out["vol_20"] = logret1.rolling(20).std()

    # RSI(14) — Wilder's smoothing, centered at 0
    delta = close.diff()
    gain  = delta.clip(lower=0)
    loss  = (-delta).clip(lower=0)
    avg_g = gain.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    avg_l = loss.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rs    = avg_g / avg_l.replace(0, np.nan)
    out["rsi_14"] = (100 - 100 / (1 + rs)) / 100.0 - 0.5

    # MACD(12,26,9) — normalized by price
    ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    macd  = (ema12 - ema26) / close
    sig   = macd.ewm(span=9, adjust=False, min_periods=9).mean()
    out["macd_line"]   = macd
    out["macd_signal"] = sig
    out["macd_hist"]   = macd - sig

    # ATR(14) — normalized by price
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low  - prev_close).abs(),
    ], axis=1).max(axis=1)
    out["atr_14"] = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean() / close

    # Bollinger position (close relative to ±2σ bands)
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    out["bb_pos"] = (close - sma20) / (2 * std20).replace(0, np.nan)

    # Volume z-score (20d)
    vm = volume.rolling(20).mean()
    vs = volume.rolling(20).std()
    out["volume_z"] = (volume - vm) / vs.replace(0, np.nan)

    # Intraday range relative to close
    out["hl_range"] = (high - low) / close

    # Close relative to SMAs
    out["close_sma20_rel"] = close / sma20 - 1
    out["close_sma50_rel"] = close / close.rolling(50).mean() - 1

    return out[FEATURE_COLUMNS]


def compute_target(df: pd.DataFrame, horizon: int) -> np.ndarray:
    close = df["adj_close"].astype(float).values     # ← adjusted
    y = np.full(len(df), np.nan, dtype=np.float32)
    if len(df) > horizon:
        y[:-horizon] = np.log(close[horizon:] / close[:-horizon]).astype(np.float32)
    return y

# --------------------------------------------------------------------------- #
#  Feature state — standardized ONCE on train, then frozen
# --------------------------------------------------------------------------- #
@dataclass
class FeatureState:
    columns:    list[str]
    mean:       np.ndarray
    std:        np.ndarray
    warmup:     int
    fit_start:  str
    fit_end:    str
    fit_days:   int
    version:    int = 1

    def summary(self) -> dict:
        return {
            "n_features":   len(self.columns),
            "columns":      self.columns,
            "warmup":       self.warmup,
            "fit_range":    [self.fit_start, self.fit_end],
            "fit_days":     self.fit_days,
        }


def fit_feature_state(store: DataStore, warmup: int = WARMUP) -> FeatureState:
    """Fit standardization params on TRAIN rows only. Never sees test/replay."""
    train_df = store.get_train()
    if len(train_df) < warmup + 10:
        raise RuntimeError(f"train slice too small: {len(train_df)} bars, need ≥ {warmup + 10}")

    feats = compute_features(train_df).iloc[warmup:].dropna()
    if len(feats) < 10:
        raise RuntimeError(f"not enough clean train rows after warmup: {len(feats)}")

    mean = feats.mean().values.astype(np.float64)
    std  = feats.std().values.astype(np.float64)
    std  = np.maximum(std, 1e-8)                 # guard against zero-variance columns

    return FeatureState(
        columns=list(feats.columns),
        mean=mean,
        std=std,
        warmup=warmup,
        fit_start=str(train_df["date"].iloc[0].date()),
        fit_end=str(train_df["date"].iloc[-1].date()),
        fit_days=len(train_df),
    )


def save_state(state: FeatureState, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = asdict(state)
    data["mean"] = data["mean"].tolist()
    data["std"]  = data["std"].tolist()
    p.write_text(json.dumps(data, indent=2))


def load_state(path: str | Path) -> FeatureState:
    data = json.loads(Path(path).read_text())
    data["mean"] = np.array(data["mean"], dtype=np.float64)
    data["std"]  = np.array(data["std"],  dtype=np.float64)
    return FeatureState(**data)


# --------------------------------------------------------------------------- #
#  Window builders
# --------------------------------------------------------------------------- #
def _empty(lookback: int, n_features: int):
    return (
        np.empty((0, lookback, n_features), dtype=np.float32),
        np.empty(0, dtype=np.float32),
        [],
        np.empty(0, dtype=np.float32),
    )


def build_windows_for_range(
    store: DataStore,
    state: FeatureState,
    lookback: int,
    horizon: int,
    date_range: list[str],
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """
    Build (X, y, dates, close_at_end) for a contiguous range (train or test).

    - Feature source is `get_history_until(last date in range)` → warmup-safe,
      leak-safe by construction.
    - Only windows whose END date is in `date_range` and whose forward label
      is fully observable are kept.
    """
    if not date_range:
        return _empty(lookback, len(state.columns))

    src = store.get_history_until(date_range[-1])
    feats   = compute_features(src)
    y_all   = compute_target(src, horizon)
    dates   = src["date"].dt.date.astype(str).values
    closes  = src["adj_close"].astype(float).values  # ← adjusted (was: src["close"])
    in_rng  = set(date_range)
    arr     = feats.values.astype(np.float32)

    X, y, d, c = [], [], [], []
    for i in range(lookback - 1, len(src)):
        if dates[i] not in in_rng:
            continue
        if np.isnan(y_all[i]):
            continue
        win = arr[i - lookback + 1 : i + 1]
        if np.isnan(win).any():
            continue
        X.append((win - state.mean) / state.std)
        y.append(y_all[i])
        d.append(dates[i])
        c.append(closes[i])

    if not X:
        return _empty(lookback, len(state.columns))

    return (np.stack(X).astype(np.float32),
            np.array(y, dtype=np.float32),
            d,
            np.array(c, dtype=np.float32))


def build_replay_window(
    store: DataStore,
    state: FeatureState,
    sim_date,
    lookback: int,
) -> np.ndarray | None:
    """Single (1, lookback, F) input for replay/live. None if not enough history."""
    src = store.get_history_until(sim_date)
    if len(src) < lookback + state.warmup:
        return None
    feats = compute_features(src).iloc[-lookback:].values.astype(np.float32)
    if np.isnan(feats).any():
        return None
    return ((feats - state.mean) / state.std)[np.newaxis, ...]