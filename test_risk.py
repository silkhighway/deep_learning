"""
Risk agent unit tests. Pure logic — no model, no DB.
Run:  python test_risk.py
"""
from __future__ import annotations
import json, tempfile, traceback
from pathlib import Path


def hr(t): print(f"\n{'─'*64}\n  {t}\n{'─'*64}")
def check(c, m): print(f"  [{'PASS' if c else 'FAIL'}]  {m}"); return bool(c)


def _dec(ts="2025-01-01", target=0, conv=1.0, price=100.0):
    from agents.strategie import Decision
    return Decision(
        ts=ts, ticker="AMD", target_position=target,
        pred_logret=0.01 * target, conviction=conv, price=price,
        model_version="abc123", strategy_version="0.2.0",
        reason="test",
    )


# --------------------------------------------------------------------------- #
def test_initial_state():
    hr("1. Initial state")
    from agents.risk import RiskAgent
    r = RiskAgent()
    ok = True
    ok &= check(r.position == 0, "position = 0")
    ok &= check(abs(r.cash - 100_000) < 1e-9, "cash = initial capital")
    ok &= check(abs(r.peak_equity - 100_000) < 1e-9, "peak equity = initial capital")
    ok &= check(not r.halt_today and not r.halted_dd, "no halts")
    return ok


# --------------------------------------------------------------------------- #
def test_long_entry_sizing():
    hr("2. Long entry sizing")
    from agents.risk import RiskAgent, RiskOrder
    r = RiskAgent(config={"max_position_notional_pct": 0.5, "conviction_cap": 2.0,
                          "min_conviction": 0.0})
    r.mark_to_market(100.0)
    # weight = min(1.0/2.0, 1.0) = 0.5
    # notional = 1 * 100_000 * 0.5 * 0.5 = 25_000  →  250 shares @ 100
    o = r.evaluate(_dec(target=1, conv=1.0, price=100.0))
    ok = True
    ok &= check(isinstance(o, RiskOrder), f"emitted order: {type(o).__name__}")
    if isinstance(o, RiskOrder):
        ok &= check(o.side == "buy", f"side = {o.side}")
        ok &= check(o.qty == 250, f"qty = {o.qty} (expected 250)")
        ok &= check(abs(o.notional - 25_000) < 1, f"notional = {o.notional:.0f}")
        ok &= check(o.current_position == 0 and o.new_position == 250, "position 0 → 250")
    return ok


# --------------------------------------------------------------------------- #
def test_conviction_scales_size():
    hr("3. Higher conviction → larger position")
    from agents.risk import RiskAgent
    r = RiskAgent(config={"max_position_notional_pct": 0.5, "conviction_cap": 3.0,
                          "min_conviction": 0.0})
    r.mark_to_market(100.0)
    o_lo = r.evaluate(_dec(target=1, conv=1.0))
    r2 = RiskAgent(config={"max_position_notional_pct": 0.5, "conviction_cap": 3.0,
                           "min_conviction": 0.0})
    r2.mark_to_market(100.0)
    o_hi = r2.evaluate(_dec(target=1, conv=2.0))
    ok = True
    ok &= check(o_hi.qty > o_lo.qty,
                f"conv 2.0 → {o_hi.qty} shares > conv 1.0 → {o_lo.qty} shares")
    return ok


# --------------------------------------------------------------------------- #
def test_min_conviction_gate():
    hr("4. min_conviction gate")
    from agents.risk import RiskAgent, Rejection
    r = RiskAgent(config={"min_conviction": 1.0, "max_position_notional_pct": 0.5})
    r.mark_to_market(100.0)
    res = r.evaluate(_dec(target=1, conv=0.3))
    ok = check(isinstance(res, Rejection) and "below_min_conviction" in res.reason,
               f"conv=0.3 rejected: {type(res).__name__}")
    return ok


# --------------------------------------------------------------------------- #
def test_min_notional_gate():
    hr("5. min_notional gate")
    from agents.risk import RiskAgent, Rejection
    # target_notional = 100_000 * 0.006 * (1/3) = 200  →  2 shares @ 100
    # delta_notional = 200 < min_trade_notional 500  →  Rejection
    r = RiskAgent(config={"max_position_notional_pct": 0.006,
                          "conviction_cap": 3.0,
                          "min_trade_notional": 500,
                          "min_conviction": 0.0})
    r.mark_to_market(100.0)
    res = r.evaluate(_dec(target=1, conv=1.0))
    ok = check(isinstance(res, Rejection) and "below_min_notional" in res.reason,
               f"tiny trade rejected: "
               f"{res.reason if isinstance(res, Rejection) else type(res).__name__}")
    return ok


# --------------------------------------------------------------------------- #
def test_position_flip():
    hr("6. Long → short flip")
    from agents.risk import RiskAgent, RiskOrder
    r = RiskAgent(config={"max_position_notional_pct": 0.5, "conviction_cap": 2.0,
                          "min_conviction": 0.0, "min_trade_notional": 100})
    r.mark_to_market(100.0)
    o1 = r.evaluate(_dec(target=1, conv=2.0))
    r.apply_fill(o1, 100.0)
    ok = check(r.position == o1.qty, f"after buy: position={r.position}")
    o2 = r.evaluate(_dec(target=-1, conv=2.0))
    ok &= check(isinstance(o2, RiskOrder) and o2.side == "sell",
                f"flip emits sell: {o2.side if isinstance(o2, RiskOrder) else type(o2).__name__}")
    if isinstance(o2, RiskOrder):
        ok &= check(o2.qty == 2 * o1.qty, f"flip qty {o2.qty} = 2× {o1.qty}")
        ok &= check(o2.new_position == -o1.qty, f"new position = {-o1.qty}")
    return ok


# --------------------------------------------------------------------------- #
def test_daily_loss_halt():
    hr("7. Daily loss halt flattens & rejects")
    from agents.risk import RiskAgent, RiskOrder
    r = RiskAgent(config={"max_position_notional_pct": 0.5, "conviction_cap": 2.0,
                          "min_conviction": 0.0, "min_trade_notional": 100,
                          "max_daily_loss_pct": 0.02})
    # open a long
    r.mark_to_market(100.0)
    o = r.evaluate(_dec(ts="2025-01-01", target=1, conv=2.0))
    r.apply_fill(o, 100.0)
    # simulate a big drop next bar (mark-to-market) — equity falls
    r.mark_to_market(90.0)
    res = r.evaluate(_dec(ts="2025-01-01", target=1, conv=2.0))    # same day
    ok = check(r.halt_today, "halt_today flag set")
    ok &= check(isinstance(res, RiskOrder) and res.reason == "daily_loss_halt_flatten",
                f"flatten emitted: "
                f"{res.reason if isinstance(res, RiskOrder) else type(res).__name__}")
    return ok


# --------------------------------------------------------------------------- #
def test_drawdown_halt():
    hr("8. Drawdown halt persists")
    from agents.risk import RiskAgent, Rejection
    r = RiskAgent(config={"max_position_notional_pct": 0.5, "conviction_cap": 2.0,
                          "min_conviction": 0.0, "max_drawdown_pct": 0.05})
    r.mark_to_market(100.0)
    r.peak_equity = 100_000
    # simulate a 6% loss in equity (no position → just shift cash)
    r.cash = 94_000
    r.mark_to_market(100.0)
    res = r.evaluate(_dec(ts="2025-01-02", target=1, conv=2.0))
    ok = check(r.halted_dd, "halted_dd flag set")
    ok &= check(isinstance(res, Rejection) and "drawdown_halt" in res.reason,
                f"rejection reason: "
                f"{res.reason if isinstance(res, Rejection) else type(res).__name__}")
    return ok


# --------------------------------------------------------------------------- #
def test_determinism():
    hr("9. Determinism — same inputs, same outputs")
    from agents.risk import RiskAgent
    a = RiskAgent(config={"max_position_notional_pct": 0.5, "conviction_cap": 2.0,
                          "min_conviction": 0.0, "min_trade_notional": 100})
    b = RiskAgent(config={"max_position_notional_pct": 0.5, "conviction_cap": 2.0,
                          "min_conviction": 0.0, "min_trade_notional": 100})
    a.mark_to_market(100.0); b.mark_to_market(100.0)
    ok = True
    for target, conv in [(1, 2.0), (0, 1.0), (-1, 2.0)]:
        oa = a.evaluate(_dec(target=target, conv=conv))
        ob = b.evaluate(_dec(target=target, conv=conv))
        ok &= check(oa == ob, f"target={target:+d} conv={conv}: identical")
        if oa is not None: a.apply_fill(oa, 100.0)
        if ob is not None: b.apply_fill(ob, 100.0)
    return ok


# --------------------------------------------------------------------------- #
def test_journal():
    hr("10. Journal writes orders and rejections")
    from agents.risk import RiskAgent
    with tempfile.TemporaryDirectory() as td:
        jp = Path(td) / "risk.jsonl"
        r = RiskAgent(config={"max_position_notional_pct": 0.5, "conviction_cap": 2.0,
                              "min_conviction": 0.5, "min_trade_notional": 100},
                      journal_path=jp)
        r.mark_to_market(100.0)
        # order → journaled inside evaluate
        o = r.evaluate(_dec(target=1, conv=2.0))
        r.apply_fill(o, 100.0)
        # rejection → journaled inside _reject
        r.evaluate(_dec(target=1, conv=0.1))

        lines = jp.read_text().strip().split("\n")
        ok = check(len(lines) == 2, f"{len(lines)} lines journaled (expected 2)")
        recs = [json.loads(l) for l in lines]
        ok &= check("side" in recs[0], "line 1 is an order (has 'side')")
        ok &= check("reason" in recs[1] and "below_min" in recs[1]["reason"],
                    "line 2 is a rejection with 'below_min' reason")
    return ok


# --------------------------------------------------------------------------- #
def main() -> int:
    results = []
    for name, fn in [
        ("initial_state",       test_initial_state),
        ("long_entry_sizing",   test_long_entry_sizing),
        ("conviction_scaling",  test_conviction_scales_size),
        ("min_conviction_gate", test_min_conviction_gate),
        ("min_notional_gate",   test_min_notional_gate),
        ("position_flip",       test_position_flip),
        ("daily_loss_halt",     test_daily_loss_halt),
        ("drawdown_halt",       test_drawdown_halt),
        ("determinism",         test_determinism),
        ("journal",             test_journal),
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