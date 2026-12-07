from __future__ import annotations

import argparse
import json
from datetime import date, timedelta

import pandas as pd
import yfinance as yf

from . import config
from .store import DataStore


def _flatten(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


def fetch_amd(start: str, end: str | None = None, ticker: str = config.TICKER) -> pd.DataFrame:
    raw = yf.download(
        ticker, start=start, end=end, interval="1d",
        auto_adjust=False, actions=False, progress=False,
    )
    if raw.empty:
        return pd.DataFrame(columns=config.PRICE_COLUMNS)

    raw = _flatten(raw).reset_index()
    raw.columns = [str(c).lower().replace(" ", "_") for c in raw.columns]

    close = raw["close"].astype(float)
    adj   = raw["adj_close"].astype(float) if "adj_close" in raw else close.copy()
    adj   = adj.fillna(close)                       # ← some ancient bars lack adj_close

    return pd.DataFrame({
        "date":      pd.to_datetime(raw["date"]).dt.date,
        "open":      raw["open"].astype(float),
        "high":      raw["high"].astype(float),
        "low":       raw["low"].astype(float),
        "close":     close,
        "adj_close": adj,
        "volume":    raw["volume"].fillna(0).astype("int64"),
        "source":    "yfinance",
    })


def ingest(store: DataStore, full: bool = False) -> int:
    last = None if full else store.last_date()
    if full or not last:
        start = config.HISTORY_START
    else:
        # 5-day overlap so a missed day or a corrected bar gets refreshed.
        start = (date.fromisoformat(last) - timedelta(days=5)).isoformat()
    return store.upsert_prices(fetch_amd(start=start))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="rebuild from HISTORY_START")
    args = ap.parse_args()

    store = DataStore()
    n = ingest(store, full=args.full)
    store.sanity_check()
    print(f"upserted {n} rows | last bar = {store.last_date()}")
    print(json.dumps(store.summary(), indent=2, default=str))