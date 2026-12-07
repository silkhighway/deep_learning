from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Iterator

import pandas as pd

from . import config


# --------------------------------------------------------------------------- #
#  Split plan
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SplitPlan:
    train:  list[str]     # sorted ISO dates, < test start
    test:   list[str]     # sorted ISO dates, < cutoff
    replay: list[str]     # cutoff <= d <= as_of
    cutoff: str           # ISO date — first live day
    as_of:  str           # ISO date — "today" for this run


def compute_split_plan(
    dates: list[str],
    cutoff: date,
    as_of: date,
    test_window_days: int,
) -> SplitPlan:
    """Pure function. `dates` must be sorted ascending ISO strings."""
    c, a = cutoff.isoformat(), as_of.isoformat()
    pre  = [d for d in dates if d < c]
    post = [d for d in dates if d >= c]

    if test_window_days > 0:
        test  = pre[-test_window_days:]
        train = pre[:-test_window_days]
    else:
        train, test = pre, []

    replay = [d for d in post if d <= a]

    return SplitPlan(
        train=train, test=test, replay=replay,
        cutoff=c, as_of=a,
    )


# --------------------------------------------------------------------------- #
#  DataStore — the only class agents touch
# --------------------------------------------------------------------------- #
class DataStore:
    def __init__(
        self,
        db_path: Path | str | None = None,
        ticker: str | None = None,
        as_of: date | None = None,
    ):
        self.db_path = Path(db_path or config.DB_PATH)
        self.ticker  = ticker or config.TICKER
        self.as_of   = as_of or date.today()
        self.cutoff  = config.live_cutoff(self.as_of)

        self._init_schema()
        self._plan: SplitPlan | None = None

    # ----------------------------------------------------------- infra
    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as c:
            c.executescript(config.SCHEMA_PATH.read_text())

    def _read(self, sql: str, params: tuple = ()) -> pd.DataFrame:
        with self._connect() as c:
            return pd.read_sql_query(sql, c, params=params)

    # ----------------------------------------------------------- writes
    def upsert_prices(self, df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        df = df.copy()
        df["ticker"]      = self.ticker
        df["ingested_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        df["date"]        = pd.to_datetime(df["date"]).dt.date.astype(str)

        cols = ["ticker", "date", "open", "high", "low", "close",
                "adj_close", "volume", "source", "ingested_at"]
        df = df.reindex(columns=cols)
        rows = list(df.where(pd.notna(df), None).itertuples(index=False, name=None))

        sql = """
        INSERT INTO prices
            (ticker,date,open,high,low,close,adj_close,volume,source,ingested_at)
        VALUES (?,?,?,?,?,?,?,?,?,?)
        ON CONFLICT(ticker,date) DO UPDATE SET
            open=excluded.open, high=excluded.high, low=excluded.low,
            close=excluded.close, adj_close=excluded.adj_close,
            volume=excluded.volume, source=excluded.source,
            ingested_at=excluded.ingested_at
        """
        with self._connect() as c:
            c.executemany(sql, rows)
        self._plan = None
        return len(df)

    def mark_processed(self, d: date) -> None:
        with self._connect() as c:
            c.execute(
                "INSERT INTO replay_state(ticker,last_processed_date,updated_at)"
                " VALUES (?,?,?)"
                " ON CONFLICT(ticker) DO UPDATE SET"
                "   last_processed_date=excluded.last_processed_date,"
                "   updated_at=excluded.updated_at",
                (self.ticker, d.isoformat(),
                 datetime.now(timezone.utc).isoformat(timespec="seconds")),
            )

    def last_processed(self) -> str | None:
        with self._connect() as c:
            r = c.execute(
                "SELECT last_processed_date FROM replay_state WHERE ticker=?",
                (self.ticker,),
            ).fetchone()
        return r[0] if r else None

    # ----------------------------------------------------------- reads
    def last_date(self) -> str | None:
        with self._connect() as c:
            r = c.execute(
                "SELECT MAX(date) FROM prices WHERE ticker=?", (self.ticker,)
            ).fetchone()
        return r[0]

    def all_dates(self) -> list[str]:
        df = self._read(
            "SELECT date FROM prices WHERE ticker=? ORDER BY date", (self.ticker,)
        )
        return df["date"].tolist()

    def _range(self, dates: list[str]) -> pd.DataFrame:
        """Fetch a contiguous, sorted range of dates (uses BETWEEN, not IN — avoids SQLite's 999-param limit)."""
        if not dates:
            return pd.DataFrame(columns=config.PRICE_COLUMNS)
        lo, hi = dates[0], dates[-1]
        df = self._read(
            "SELECT date,open,high,low,close,adj_close,volume"
            " FROM prices WHERE ticker=? AND date BETWEEN ? AND ? ORDER BY date",
            (self.ticker, lo, hi),
        )
        df["date"] = pd.to_datetime(df["date"])
        return df.reset_index(drop=True)

    # ----------------------------------------------------------- split plan
    @property
    def plan(self) -> SplitPlan:
        if self._plan is None:
            self._plan = compute_split_plan(
                self.all_dates(), self.cutoff, self.as_of, config.TEST_WINDOW_DAYS
            )
        return self._plan

    def get_train(self) -> pd.DataFrame:  return self._range(self.plan.train)
    def get_test(self)  -> pd.DataFrame:  return self._range(self.plan.test)
    def get_replay(self)-> pd.DataFrame:  return self._range(self.plan.replay)

    # ----------------------------------------------------------- as-of API (leakage-safe)
    def get_history_until(self, as_of_date, lookback: int | None = None) -> pd.DataFrame:
        """
        Every bar with date <= as_of_date. This is the ONLY accessor agents
        should use during replay/live — it structurally prevents look-ahead.
      """
        d = pd.Timestamp(as_of_date).date().isoformat()
        df = self._read(
            "SELECT date,open,high,low,close,adj_close,volume"
            " FROM prices WHERE ticker=? AND date<=? ORDER BY date",
            (self.ticker, d),
        )
        if lookback:
            df = df.tail(lookback).reset_index(drop=True)
        if not df.empty:
            df["date"] = pd.to_datetime(df["date"])
        return df.reset_index(drop=True)

    def latest_bar(self) -> pd.Series | None:
        df = self.get_history_until(self.as_of, lookback=1)
        return None if df.empty else df.iloc[-1]

    # ----------------------------------------------------------- replay cursor
    def live_cursor(self) -> Iterator[tuple[date, pd.DataFrame]]:
        """
        Yields (sim_date, history_up_to_sim_date) for every bar in cutoff..as_of.
        main.py resumes from `last_processed()` if set.
        """
        resume = self.last_processed()
        for d in self.plan.replay:
            if resume and d <= resume:
                continue
            sim = pd.Timestamp(d).date()
            yield sim, self.get_history_until(sim)

    # ----------------------------------------------------------- sanity + summary
    def sanity_check(self) -> None:
        p = self.plan
        assert not set(p.train) & set(p.test), "train/test overlap"
        assert not set(p.test) & set(p.replay), "test/live overlap"
        if p.train and p.test:
            assert max(p.train) < min(p.test), "train after test"
        if p.test and p.replay:
            assert max(p.test) < p.cutoff <= min(p.replay), "cutoff breached"
        assert all(d <= p.as_of for d in p.replay)

    def summary(self) -> dict:
        p = self.plan
        rng = lambda xs: (xs[0], xs[-1]) if xs else None
        return {
            "ticker": self.ticker,
            "as_of": p.as_of,
            "cutoff (live starts)": p.cutoff,
            "train": {"days": len(p.train), "range": rng(p.train)},
            "test":  {"days": len(p.test),  "range": rng(p.test)},
            "replay": {"days": len(p.replay), "range": rng(p.replay)},
            "last_processed": self.last_processed(),
        }