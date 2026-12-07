"""
Verifies: purity, train-only fitting, no lookahead, window shapes, roundtrip.
Run:  python test_features.py
"""
from __future__ import annotations
import json, tempfile, traceback
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd


def hr(t): print(f"\n{'─'*64}\n  {t}\n{'─'*64}")
def check(c, m): print(f"  [{'PASS' if c else 'FAIL'}]  {m}"); return bool(c)


def _synth_df(n=200, seed=0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return pd.DataFrame({
        "date":   pd.date_range("2023-01-02", periods=n, freq="B"),
        "open":   close * (1 + rng.normal(0, 0.002, n)),
        "high":   close * (1 + np.abs(rng.normal(0, 0.01, n))),
        "low":    close * (1 - np.abs(rng.normal(0, 0.01, n))),
        "close":  close,
        "adj_close": close,
        "volume": rng.integers(1_000_000, 5_000_000, n),
    })


def test_purity():
    hr("1. compute_features is pure and leak-free")
    from database.features import compute_features, FEATURE_COLUMNS
    df = _synth_df(200)
    a = compute_features(df)
    b = compute_features(df)
    ok = check(a.equals(b), "deterministic on same input")
    ok &= check(list(a.columns) == FEATURE_COLUMNS, "column order is canonical")
    ok &= check(a.iloc[:50].isna().any().any(), "NaN during warmup (first 50 rows)")
    ok &= check(a.iloc[60:].notna().all().all(), "no NaN after warmup (row 60+)")

    # no lookahead: changing future rows cannot change past feature rows
    df2 = df.copy()
    df2.loc[150:, "close"] *= 2.0
    a2 = compute_features(df2)
    ok &= check(a.iloc[:150].equals(a2.iloc[:150]), "mutating future rows does not alter past features")
    return ok


def test_target():
    hr("2. compute_target")
    from database.features import compute_target
    df = _synth_df(50)
    y = compute_target(df, horizon=1)
    ok = check(np.isnan(y[-1]), "last row y is NaN (no future close)")
    ok &= check(not np.isnan(y[:-1]).any(), "all other y are finite")
    expected = np.log(df["close"].iloc[10] / df["close"].iloc[9])
    ok &= check(np.isclose(y[9], expected, rtol=1e-6), f"y[9] = log(C[10]/C[9])")
    return ok


def test_state_roundtrip():
    hr("3. FeatureState save/load roundtrip")
    from database.features import FeatureState, save_state, load_state
    s = FeatureState(
        columns=["a","b"], mean=np.array([1.0, -2.0]), std=np.array([3.0, 0.5]),
        warmup=60, fit_start="2015-01-02", fit_end="2026-08-13",
        fit_days=2920,
    )
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "state.json"
        save_state(s, p)
        s2 = load_state(p)
    ok = check(np.allclose(s.mean, s2.mean), "mean preserved")
    ok &= check(np.allclose(s.std,  s2.std),  "std preserved")
    ok &= check(s2.columns == s.columns, "columns preserved")
    ok &= check(s2.fit_days == s.fit_days, "metadata preserved")
    return ok


def test_fit_on_train_only():
    hr("4. State is fit on TRAIN only (no test leakage)")
    from database import DataStore
    from database.features import fit_feature_state

    with tempfile.TemporaryDirectory() as td:
        from database.ingest import fetch_amd
        store = DataStore(db_path=Path(td) / "t.sqlite", as_of=date.today())
        df = fetch_amd(start="2015-01-01", end=str(date.today()))
        if df.empty:
            print("  [skip] no network")
            return True
        store.upsert_prices(df)
        s1 = fit_feature_state(store)

        # modify the raw prices AFTER test start (i.e. during replay window)
        with store._connect() as c:
            c.execute("UPDATE prices SET close = close * 100 "
                      "WHERE date >= ?", (store.plan.replay[0],))
        store._plan = None
        s2 = fit_feature_state(store)

        ok = check(np.allclose(s1.mean, s2.mean), "mean unchanged after mutating replay-period bars")
        ok &= check(np.allclose(s1.std,  s2.std),  "std  unchanged after mutating replay-period bars")

        # modify test-period bars → still shouldn't move (fit uses train only)
        with store._connect() as c:
            c.execute("UPDATE prices SET close = close * 50 "
                      "WHERE date >= ? AND date < ?",
                      (store.plan.test[0], store.plan.cutoff))
        store._plan = None
        s3 = fit_feature_state(store)
        ok &= check(np.allclose(s1.mean, s3.mean), "mean unchanged after mutating test-period bars")
        return ok


def test_window_shapes():
    hr("5. Window shapes + no NaN in X")
    from database import DataStore
    from database.features import (
        fit_feature_state, build_windows_for_range, build_replay_window,
    )

    with tempfile.TemporaryDirectory() as td:
        from database.ingest import fetch_amd
        store = DataStore(db_path=Path(td) / "t.sqlite", as_of=date.today())
        df = fetch_amd(start="2015-01-01", end=str(date.today()))
        if df.empty:
            print("  [skip] no network")
            return True
        store.upsert_prices(df)
        store._plan = None
        state = fit_feature_state(store)

        LB, H = 60, 1
        Xtr, ytr, dtr, ctr = build_windows_for_range(store, state, LB, H, store.plan.train)
        Xte, yte, dte, cte = build_windows_for_range(store, state, LB, H, store.plan.test)
        ok = True
        ok &= check(Xtr.ndim == 3 and Xtr.shape[1] == LB and Xtr.shape[2] == len(state.columns),
                    f"train X shape {Xtr.shape}")
        ok &= check(Xte.shape[1] == LB and Xte.shape[2] == len(state.columns),
                    f"test  X shape {Xte.shape}")
        ok &= check(len(ytr) == len(Xtr) == len(dtr) == len(ctr), "train lengths aligned")
        ok &= check(len(yte) == len(Xte) == len(dte) == len(cte), "test  lengths aligned")
        ok &= check(not np.isnan(Xtr).any(), "no NaN in train X")
        ok &= check(not np.isnan(Xte).any(), "no NaN in test  X")
        ok &= check(max(dtr) < store.plan.cutoff, "all train window-ends < cutoff")
        ok &= check(max(dte) < store.plan.cutoff, "all test  window-ends < cutoff")

        # replay window at a real replay date
        sim = store.plan.replay[5]
        w = build_replay_window(store, state, sim, LB)
        ok &= check(w is not None and w.shape == (1, LB, len(state.columns)),
                    f"replay window shape {w.shape if w is not None else None}")
        ok &= check(not np.isnan(w).any(), "no NaN in replay window")

        # isolation: replay window uses NO bars after sim_date
        # note: sim comes from plan.replay, which contains ISO date strings.
        with store._connect() as c:
            c.execute("UPDATE prices SET close = close * 9 "
                      "WHERE date > ? AND date <= ?",
                      (sim, store.plan.as_of))            # ← sim, not sim.isoformat()
        w2 = build_replay_window(store, state, sim, LB)
        ok &= check(np.allclose(w, w2), "replay window unchanged after mutating future bars")
    print(f"  DEBUG  ok={ok!r}  type={type(ok).__name__}  bool(ok)={bool(ok)}")
    return ok

def main() -> int:
    results = []
    try:
        results.append(("purity",            test_purity()))
        results.append(("target",            test_target()))
        results.append(("state_roundtrip",   test_state_roundtrip()))
        results.append(("fit_train_only",    test_fit_on_train_only()))
        results.append(("window_shapes",     test_window_shapes()))
    except Exception:
        traceback.print_exc()
        results.append(("UNCAUGHT", False))

    print(f"\n{'='*64}\n  SUMMARY\n{'='*64}")
    for n, ok in results:
        print(f"  [{'PASS' if ok else 'FAIL'}]  {n}")
    all_ok = all(ok for _, ok in results)
    print(f"\n{'✔ ALL PASSED' if all_ok else '✘ SOME FAILED'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())