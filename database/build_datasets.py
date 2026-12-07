"""
Generate train/test datasets ready for the prevision agent.

Usage
-----
    python -m database.build_datasets --full          # re-ingest, refit, rebuild
    python -m database.build_datasets                 # rebuild from existing DB
    python -m database.build_datasets --lookback 60 --horizon 1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .store import DataStore
from .ingest import ingest
from .features import (
    fit_feature_state, save_state,
    build_windows_for_range, FEATURE_COLUMNS,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full",     action="store_true", help="re-ingest from HISTORY_START first")
    ap.add_argument("--lookback", type=int, default=60)
    ap.add_argument("--horizon",  type=int, default=1)
    ap.add_argument("--out",      type=str, default="data/datasets")
    args = ap.parse_args()

    store = DataStore()
    if args.full:
        n = ingest(store, full=True)
        print(f"ingested {n} rows")
    store.sanity_check()

    print(json.dumps(store.summary(), indent=2, default=str))

    state = fit_feature_state(store)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_state(state, out / "state.json")
    print("\nfeature state:", json.dumps(state.summary(), indent=2))

    X_tr, y_tr, d_tr, c_tr = build_windows_for_range(
        store, state, args.lookback, args.horizon, store.plan.train)
    X_te, y_te, d_te, c_te = build_windows_for_range(
        store, state, args.lookback, args.horizon, store.plan.test)

    np.savez_compressed(out / "train.npz",
                        X=X_tr, y=y_tr, dates=np.array(d_tr), close_at_end=c_tr)
    np.savez_compressed(out / "test.npz",
                        X=X_te, y=y_te, dates=np.array(d_te), close_at_end=c_te)

    print("\n" + "=" * 60)
    print(f"  train X {X_tr.shape}  y {y_tr.shape}  "
          f"[{d_tr[0] if d_tr else '-'} → {d_tr[-1] if d_tr else '-'}]")
    print(f"  test  X {X_te.shape}  y {y_te.shape}  "
          f"[{d_te[0] if d_te else '-'} → {d_te[-1] if d_te else '-'}]")
    print(f"  features: {len(FEATURE_COLUMNS)}  lookback: {args.lookback}  horizon: {args.horizon}")
    print(f"  saved to: {out.resolve()}")
    print("=" * 60)


if __name__ == "__main__":
    main()