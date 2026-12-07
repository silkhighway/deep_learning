"""Loads everything the dashboard needs, cached."""
from __future__ import annotations
import json
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from database import config


CHAIN   = Path("data/blockchain/chain.jsonl")
JOURN   = Path("data/journal")
MODEL   = Path("data/models/prevision")
FLAG    = Path("data/trading.enabled")


def _read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def _read_json(p: Path) -> dict:
    if not p.exists():
        return {}
    return json.loads(p.read_text())


def _all_runs() -> list[dict]:
    if not JOURN.exists():
        return []
    runs = []
    for d in sorted(JOURN.iterdir()):
        if not d.is_dir() or not (d / "summary.json").exists():
            continue
        runs.append({
            "run_id":      d.name,
            "summary":     _read_json(d / "summary.json"),
            "decisions":   _read_jsonl(d / "decisions.jsonl"),
            "orders":      _read_jsonl(d / "orders.jsonl"),
            "fills":       _read_jsonl(d / "fills.jsonl"),
            "risk":        _read_jsonl(d / "risk.jsonl"),
            "path":        str(d),
        })
    return runs


def _load_prices() -> pd.DataFrame:
    if not config.DB_PATH.exists():
        return pd.DataFrame(columns=["date", "close"])
    with sqlite3.connect(config.DB_PATH) as c:
        df = pd.read_sql_query(
            "SELECT date, open, high, low, close, volume "
            "FROM prices WHERE ticker=? ORDER BY date",
            c, params=(config.TICKER,),
        )
    return df


def _load_cursor() -> str | None:
    if not config.DB_PATH.exists():
        return None
    with sqlite3.connect(config.DB_PATH) as c:
        r = c.execute(
            "SELECT last_processed_date FROM replay_state WHERE ticker=?",
            (config.TICKER,),
        ).fetchone()
    return r[0] if r else None


@st.cache_data(ttl=2, show_spinner=False)
def load_state() -> dict:
    chain   = _read_jsonl(CHAIN)
    runs    = _all_runs()
    latest  = runs[-1] if runs else None
    prices  = _load_prices()
    cursor  = _load_cursor()
    last_bar = prices["date"].iloc[-1] if not prices.empty else None

    return {
        "chain":           chain,
        "runs":            runs,
        "latest_run":      latest,
        "prices":          prices,
        "model_metrics":   _read_json(MODEL / "metrics.json"),
        "feature_state":   _read_json(MODEL / "state_used.json"),
        "cursor":          cursor,
        "last_bar":        last_bar,
        "trading_enabled": FLAG.exists(),
        "now":             datetime.now(),
        "pending_bars":    _count_pending(prices, cursor),
    }


def _count_pending(prices: pd.DataFrame, cursor: str | None) -> int:
    if prices.empty:
        return 0
    if cursor is None:
        # from cutoff
        cutoff = config.live_cutoff(datetime.now().date()).isoformat()
        return int((prices["date"] >= cutoff).sum())
    return int((prices["date"] > cursor).sum())


def refresh():
    load_state.clear()