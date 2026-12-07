"""
End-to-end check of the database layer.
Run:   python test_database.py
Flags: --no-network   skip yfinance download (schema + split logic only)
       --keep-db      keep the temp sqlite file for inspection

Uses a throwaway DB in a temp dir — your real database/amd.sqlite
is never touched.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import traceback
from datetime import date, timedelta
from pathlib import Path


def hr(title: str) -> None:
    print(f"\n{'─' * 64}\n  {title}\n{'─' * 64}")


def check(cond: bool, msg: str) -> bool:
    print(f"  [{'PASS' if cond else 'FAIL'}]  {msg}")
    return bool(cond)


# --------------------------------------------------------------------------- #
#  1. pure split logic
# --------------------------------------------------------------------------- #
def test_compute_split_plan() -> bool:
    hr("1. compute_split_plan (pure, no DB)")
    from database import compute_split_plan

    dates = [f"2024-01-{i:02d}" for i in range(1, 31)]
    p = compute_split_plan(dates, date(2024, 1, 20), date(2024, 1, 30), 5)

    ok = True
    ok &= check(p.train[0] == "2024-01-01", f"train starts {p.train[0]}")
    ok &= check(p.train[-1] == "2024-01-14", f"train ends   {p.train[-1]}")
    ok &= check(p.test[0] == "2024-01-15", f"test  starts {p.test[0]}")
    ok &= check(p.test[-1] == "2024-01-19", f"test  ends   {p.test[-1]}")
    ok &= check(p.replay[0] == "2024-01-20", f"replay starts {p.replay[0]}")
    ok &= check(p.replay[-1] == "2024-01-30", f"replay ends   {p.replay[-1]}")
    ok &= check(len(p.train) == 14, "train count 14")
    ok &= check(len(p.test) == 5, "test count 5")
    ok &= check(len(p.replay) == 11, "replay count 11")
    ok &= check(set(p.train) & set(p.test) == set(), "no train/test overlap")
    ok &= check(set(p.test) & set(p.replay) == set(), "no test/replay overlap")

    # edge: test_window bigger than available history
    p2 = compute_split_plan(dates, date(2024, 1, 5), date(2024, 1, 30), 100)
    ok &= check(p2.train == [], "oversized test_window → empty train")
    ok &= check(len(p2.test) == 4, "oversized test_window → all pre-cutoff goes to test")

    # edge: test_window == 0
    p3 = compute_split_plan(dates, date(2024, 1, 20), date(2024, 1, 30), 0)
    ok &= check(p3.test == [], "test_window=0 → no test")
    ok &= check(len(p3.train) == 19, "test_window=0 → all pre-cutoff goes to train")

    return ok


# --------------------------------------------------------------------------- #
#  2. schema init
# --------------------------------------------------------------------------- #
def test_schema_init(db_path: Path) -> bool:
    hr("2. schema init on fresh DB")
    from database import DataStore

    store = DataStore(db_path=db_path, as_of=date.today())
    ok = True
    ok &= check(db_path.exists(), f"file created at {db_path.name}")

    with store._connect() as c:
        tables = {r[0] for r in c.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )}
    ok &= check("prices" in tables, "prices table present")
    ok &= check("replay_state" in tables, "replay_state table present")

    # re-init is idempotent
    try:
        DataStore(db_path=db_path, as_of=date.today())
        ok &= check(True, "re-init on existing DB does not crash")
    except Exception as e:
        ok &= check(False, f"re-init crashed: {e}")

    return ok


# --------------------------------------------------------------------------- #
#  3. fetch + idempotent upsert
# --------------------------------------------------------------------------- #
def test_fetch_and_upsert(store) -> bool:
    hr("3. fetch_amd + upsert idempotency (network)")
    from database.ingest import fetch_amd

    df = fetch_amd(start="2024-01-01", end="2024-03-01")
    ok = True
    ok &= check(not df.empty, f"fetch returned {len(df)} rows")
    expected = {"date", "open", "high", "low", "close", "adj_close", "volume", "source"}
    ok &= check(expected <= set(df.columns), f"columns {sorted(df.columns)}")
    ok &= check(df["date"].is_monotonic_increasing, "dates ascending")
    ok &= check(df["close"].notna().all(), "close has no NaN")
    ok &= check((df["volume"] >= 0).all(), "volume non-negative")
    ok &= check(df["high"].ge(df["low"]).all(), "high >= low on every bar")

    n1 = store.upsert_prices(df)
    n2 = store.upsert_prices(df)          # same rows again
    ok &= check(n1 == len(df), f"first upsert stored {n1} rows")
    ok &= check(n2 == len(df), f"second upsert reports {n2} rows")

    with store._connect() as c:
        total = c.execute(
            "SELECT COUNT(*) FROM prices WHERE ticker=?", (store.ticker,)
        ).fetchone()[0]
    ok &= check(total == len(df), f"row count after double-upsert = {total} (idempotent)")
    return ok


# --------------------------------------------------------------------------- #
#  4. full ingest
# --------------------------------------------------------------------------- #
def test_full_ingest(store) -> bool:
    hr("4. full ingest from HISTORY_START (network, ~5–15s)")
    from database.ingest import ingest

    n = ingest(store, full=True)
    ok = True
    ok &= check(n > 0, f"upserted {n} rows")
    last = store.last_date()
    ok &= check(last is not None, f"max date in DB = {last}")
    return ok


# --------------------------------------------------------------------------- #
#  5. summary + sanity + leakage
# --------------------------------------------------------------------------- #
def test_summary_and_leakage(store) -> bool:
    hr("5. sanity_check + summary + leakage firewall")

    # store was created before ingest → plan cache is stale unless you fixed it
    # rebuild to force recompute if the fix hasn't been applied yet
    from database import DataStore
    store = DataStore(db_path=store.db_path, as_of=store.as_of)

    ok = True
    try:
        store.sanity_check()
        ok &= check(True, "sanity_check passed")
    except AssertionError as e:
        ok &= check(False, f"sanity_check FAILED: {e}")

    s = store.summary()
    print(json.dumps(s, indent=2, default=str))

    if s["train"]["range"] and s["test"]["range"]:
        ok &= check(s["train"]["range"][1] < s["test"]["range"][0],
                    "train ends before test starts")
    if s["test"]["range"]:
        ok &= check(s["test"]["range"][1] < s["cutoff (live starts)"],
                    "test ends before cutoff")
    if s["replay"]["range"]:
        ok &= check(s["replay"]["range"][0] >= s["cutoff (live starts)"],
                    "replay starts at/after cutoff")
        ok &= check(s["replay"]["range"][1] <= s["as_of"],
                    "replay ends at/before as_of")

    # leakage firewall
    sim = date.today() - timedelta(weeks=2)
    hist = store.get_history_until(sim)
    ok &= check(not hist.empty, f"get_history_until({sim}) non-empty ({len(hist)} bars)")
    ok &= check(hist["date"].max().date() <= sim,
                f"max bar {hist['date'].max().date()} <= sim date {sim}")

    short = store.get_history_until(sim, lookback=5)
    ok &= check(len(short) == 5, f"lookback=5 returned {len(short)} bars")
    return ok


# --------------------------------------------------------------------------- #
#  6. replay cursor + resume
# --------------------------------------------------------------------------- #
def test_replay_cursor(store) -> bool:
    hr("6. live_cursor + replay_state resumability")
    from database import DataStore
    store = DataStore(db_path=store.db_path, as_of=store.as_of)

    # wipe any prior state
    with store._connect() as c:
        c.execute("DELETE FROM replay_state WHERE ticker=?", (store.ticker,))

    plan = store.plan
    cursor = list(store.live_cursor())
    ok = True
    ok &= check(len(cursor) == len(plan.replay),
                f"cursor yielded {len(cursor)} items (replay has {len(plan.replay)})")

    if cursor:
        first_date, first_hist = cursor[0]
        ok &= check(first_date.isoformat() == plan.replay[0],
                    f"first sim date {first_date} == replay[0] {plan.replay[0]}")
        ok &= check(first_hist["date"].max().date() <= first_date,
                    "first cursor history is leak-free")

        store.mark_processed(first_date)
        ok &= check(store.last_processed() == first_date.isoformat(),
                    f"last_processed() = {store.last_processed()}")

        cursor2 = list(store.live_cursor())
        ok &= check(len(cursor2) == len(cursor) - 1,
                    f"resumed cursor yielded {len(cursor2)} (was {len(cursor)})")
        ok &= check(all(d > first_date for d, _ in cursor2),
                    "resumed cursor has no dates <= processed date")

    # clean up
    with store._connect() as c:
        c.execute("DELETE FROM replay_state WHERE ticker=?", (store.ticker,))
    return ok


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-network", action="store_true")
    ap.add_argument("--keep-db", action="store_true")
    args = ap.parse_args()

    tmpdir = Path(tempfile.mkdtemp(prefix="amddb_"))
    db_path = tmpdir / "test.sqlite"
    print(f"temp DB: {db_path}")

    results: list[tuple[str, bool]] = []
    try:
        results.append(("compute_split_plan", test_compute_split_plan()))
        results.append(("schema_init",        test_schema_init(db_path)))

        from database import DataStore
        store = DataStore(db_path=db_path, as_of=date.today())

        if args.no_network:
            print("\n[skipped] network tests (--no-network)")
        else:
            results.append(("fetch_upsert",   test_fetch_and_upsert(store)))
            results.append(("full_ingest",    test_full_ingest(store)))
            results.append(("summary_leakage", test_summary_and_leakage(store)))
            results.append(("replay_cursor",  test_replay_cursor(store)))

    except Exception:
        traceback.print_exc()
        results.append(("UNCAUGHT", False))
    finally:
        if not args.keep_db:
            shutil.rmtree(tmpdir, ignore_errors=True)
        else:
            print(f"\nkept DB at {db_path}")

    print(f"\n{'=' * 64}\n  SUMMARY\n{'=' * 64}")
    for name, ok in results:
        print(f"  [{'PASS' if ok else 'FAIL'}]  {name}")
    all_ok = all(ok for _, ok in results)
    print(f"\n{'✔ ALL PASSED' if all_ok else '✘ SOME FAILED'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())