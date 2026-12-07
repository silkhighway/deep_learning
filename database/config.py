from datetime import date, timedelta
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "amd.sqlite"
SCHEMA_PATH = BASE_DIR / "schema.sql"

TICKER = "AMD"
TIMESTEP = "1d"
HISTORY_START = "1970-01-01"        # earliest bar for full ingest

LIVE_CUTOFF_WEEKS = 4               # "4 weeks ago"
TEST_WINDOW_DAYS = 60               # trading days held out before the cutoff

# Columns every agent is guaranteed to receive, in this order.
PRICE_COLUMNS = ["date", "open", "high", "low", "close", "adj_close", "volume"]


def live_cutoff(as_of: date | None = None) -> date:
    """cutoff = as_of - 4 weeks. Rolling, recomputed each run."""
    as_of = as_of or date.today()
    return as_of - timedelta(weeks=LIVE_CUTOFF_WEEKS)