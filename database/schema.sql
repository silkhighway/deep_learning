PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS prices (
    ticker      TEXT    NOT NULL,
    date        TEXT    NOT NULL,          -- ISO 'YYYY-MM-DD'
    open        REAL    NOT NULL,
    high        REAL    NOT NULL,
    low         REAL    NOT NULL,
    close       REAL    NOT NULL,
    adj_close   REAL    NOT NULL,
    volume      INTEGER NOT NULL,
    source      TEXT    NOT NULL DEFAULT 'yfinance',
    ingested_at TEXT    NOT NULL,
    PRIMARY KEY (ticker, date)
);

CREATE INDEX IF NOT EXISTS idx_prices_ticker_date
    ON prices (ticker, date);

-- Persists where the live replay cursor stopped, so a crash doesn't restart from cutoff.
CREATE TABLE IF NOT EXISTS replay_state (
    ticker              TEXT PRIMARY KEY,
    last_processed_date TEXT,
    updated_at          TEXT NOT NULL
);