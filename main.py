#!/usr/bin/env python3
"""main.py — replay pending bars, optionally continue live. One entry point.

  python main.py            replay any pending bars (from cursor → today), exit
  python main.py --live     replay, then loop: ingest → process → sleep

Pause/resume: if data/trading.enabled does not exist, main.py refuses to run.
Toggle from the dashboard sidebar, or manually:  touch data/trading.enabled
"""
import argparse
import time
import traceback
from datetime import date
from pathlib import Path

from database import DataStore, config
from database.ingest import ingest
from agents.prevision import PrevisionAgent
from agents.execution import run_pipeline_over_bars


TRADING_FLAG = Path("data/trading.enabled")


def pending_bars(store) -> list[str]:
    """All DB bars between the cursor (or cutoff) and today."""
    last = store.last_processed()
    dates = store.all_dates()
    if last is None:
        return [d for d in dates if d >= store.cutoff.isoformat()]
    return [d for d in dates if d > last]


def process(store, prevision, args) -> bool:
    """Run the pipeline over all pending bars. Returns True if anything ran."""
    bars = pending_bars(store)
    if not bars:
        print(f"[main] up to date (last_processed={store.last_processed()})")
        return False
    print(f"[main] {len(bars)} pending bars: {bars[0]} → {bars[-1]}")
    run_pipeline_over_bars(
        store, prevision, bars[0], bars[-1],
        blockchain_path=args.chain, initial_capital=args.capital,
    )
    return True


def main():
    ap = argparse.ArgumentParser(description="AMD AI trading engine")
    ap.add_argument("--live",     action="store_true", help="continue after replay")
    ap.add_argument("--chain",    default="data/blockchain/chain.jsonl")
    ap.add_argument("--capital",  type=float, default=100_000.0)
    ap.add_argument("--interval", type=int,   default=3600,
                    help="live loop sleep in seconds (default 3600)")
    args = ap.parse_args()

    # pause gate
    if not TRADING_FLAG.exists():
        print(f"[main] trading paused — enable via dashboard "
              f"or: touch {TRADING_FLAG}")
        return

    store     = DataStore()
    prevision = PrevisionAgent.load("data/models/prevision")

    # replay uses cached DB; only --live refreshes from yfinance
    if args.live:
        ingest(store, full=False)
        store._plan = None

    process(store, prevision, args)

    if not args.live:
        return

    print(f"[live] interval={args.interval}s  Ctrl-C to stop")
    while True:
        try:
            time.sleep(args.interval)
            ingest(store, full=False)
            store.as_of  = date.today()
            store.cutoff = config.live_cutoff(store.as_of)
            store._plan  = None
            process(store, prevision, args)
        except KeyboardInterrupt:
            print("\n[live] stopped")
            return
        except Exception:
            traceback.print_exc()


if __name__ == "__main__":
    main()