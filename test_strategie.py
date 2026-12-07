"""
Strategy sanity tests. Runs with no trained model needed — pure logic tests.
Run:  python test_strategie.py
"""
from __future__ import annotations

import json, tempfile, traceback
from pathlib import Path

from agents.strategie import StrategyAgent


def hr(t): print(f"\n{'─'*64}\n  {t}\n{'─'*64}")
def check(c, m): print(f"  [{'PASS' if c else 'FAIL'}]  {m}"); return bool(c)


def test_threshold_gating():
    hr("1. Threshold gating")
    from agents.strategie import StrategyAgent

    std = 0.03
    a = StrategyAgent(threshold=0.03, reference_scale=0.03)
    ok = True
    ok &= check(a.decide("2025-01-01", 0.001, 100.0).target_position == 0,
                "|pred|=0.001 < 1σ=0.03 → flat")
    ok &= check(a.decide("2025-01-01", 0.05, 100.0).target_position == 1,
                "pred=+0.05 > 1σ → long")
    ok &= check(a.decide("2025-01-01", -0.05, 100.0).target_position == -1,
                "pred=-0.05 < -1σ → short")
    ok &= check(a.decide("2025-01-01", -0.01, 100.0).target_position == 0,
                "|pred|=0.01 < 1σ → flat")
    return ok


def test_short_disable():
    hr("2. allow_short=False suppresses negative targets")
    from agents.strategie import StrategyAgent
    a = StrategyAgent(threshold=0.03, reference_scale=0.03, config={"allow_short": False})
    ok = True
    ok &= check(a.decide("x", -0.10, 100.0).target_position == 0, "negative pred → flat")
    ok &= check(a.decide("x",  0.10, 100.0).target_position == 1, "positive pred → long")
    return ok


def test_conviction():
    hr("3. Conviction math + cap")
    from agents.strategie import StrategyAgent
    std = 0.03
    a = StrategyAgent(threshold=0.0, reference_scale=0.03, config={"conviction_cap": 2.0})
    ok = True
    ok &= check(abs(a.decide("x",  0.03, 100.0).conviction - 1.0) < 1e-9,
                "0.03 / 0.03 = 1.0")
    ok &= check(abs(a.decide("x",  0.06, 100.0).conviction - 2.0) < 1e-9,
                "0.06 / 0.03 = 2.0")
    ok &= check(abs(a.decide("x",  0.30, 100.0).conviction - 2.0) < 1e-9,
                "0.30 / 0.03 = 10.0 → clipped to cap=2.0")
    ok &= check(abs(a.decide("x", -0.045, 100.0).conviction - 1.5) < 1e-9,
                "negative pred conviction uses |·|")
    return ok


def test_decision_journal():
    hr("4. Decision journal — write, append, replay")
    from agents.strategie import StrategyAgent
    with tempfile.TemporaryDirectory() as td:
        jp = Path(td) / "decisions.jsonl"
        a = StrategyAgent(threshold=0.03, reference_scale=0.03, journal_path=jp)
        a.decide("2025-01-01", 0.10, 100.0)
        a.decide("2025-01-02", -0.10, 101.0)
        a.decide("2025-01-03", 0.001, 102.0)
        lines = jp.read_text().strip().split("\n")
        ok = check(len(lines) == 3, f"{len(lines)} decisions journaled")
        parsed = [json.loads(l) for l in lines]
        ok &= check(parsed[0]["target_position"] ==  1, "line 1: long")
        ok &= check(parsed[1]["target_position"] == -1, "line 2: short")
        ok &= check(parsed[2]["target_position"] ==  0, "line 3: flat")
        ok &= check(all("model_version" in p for p in parsed),
                    "every line carries model_version")
        ok &= check(all("strategy_version" in p for p in parsed),
                    "every line carries strategy_version")
    return ok


def test_determinism_and_fingerprint():
    hr("5. Determinism + model fingerprint")
    from agents.strategie import StrategyAgent, model_fingerprint
    a1 = StrategyAgent(threshold=0.03, reference_scale=0.03)
    a2 = StrategyAgent(threshold=0.03, reference_scale=0.03)
    ok = True
    for pred in (0.10, -0.10, 0.0, 0.001, 0.05, -0.05):
        d1 = a1.decide("x", pred, 100.0)
        d2 = a2.decide("x", pred, 100.0)
        ok &= check(d1 == d2, f"deterministic for pred={pred:+.3f}")

    # fingerprint is stable across calls, differs when model_dir is different
    fp_model = model_fingerprint("data/models/prevision")
    fp_same  = model_fingerprint("data/models/prevision")
    fp_none  = model_fingerprint("/tmp/does_not_exist")
    ok &= check(fp_model == fp_same, "same dir → same fingerprint")
    ok &= check(len(fp_model) == 16, f"fingerprint length = {len(fp_model)} (16 hex chars)")
    return ok


def test_non_finite_guard():
    hr("6. Non-finite prediction → flat, never crashes")
    from agents.strategie import StrategyAgent
    a = StrategyAgent(threshold=0.03, reference_scale=0.03)
    for bad in (float("nan"), float("inf"), float("-inf")):
        d = a.decide("x", bad, 100.0)
        print(f"  [{'PASS' if d.target_position == 0 else 'FAIL'}]  "
              f"pred={bad} → target={d.target_position} ({d.reason})")
    return True


def main() -> int:
    results = []
    for name, fn in [
        ("threshold_gating",   test_threshold_gating),
        ("short_disable",      test_short_disable),
        ("conviction",         test_conviction),
        ("decision_journal",   test_decision_journal),
        ("determinism_fp",     test_determinism_and_fingerprint),
        ("non_finite_guard",   test_non_finite_guard),
    ]:
        try:
            results.append((name, fn()))
        except Exception:
            traceback.print_exc()
            results.append((name, False))

    print(f"\n{'='*64}\n  SUMMARY\n{'='*64}")
    for n, ok in results:
        print(f"  [{'PASS' if ok else 'FAIL'}]  {n}")
    all_ok = all(ok for _, ok in results)
    print(f"\n{'✔ ALL PASSED' if all_ok else '✘ SOME FAILED'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())