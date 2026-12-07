"""
Execution agent — takes a RiskOrder, applies slippage + fees, emits a Fill
record, and (via the caller) updates the risk ledger at the FILL price.

Contract:
  - execute(order) -> Fill
  - Deterministic: same order + same config → identical fill_id and fill_price
  - Fill carries both order_price and fill_price so audits reconstruct slippage
  - Never mutates the RiskOrder
  - Never updates the risk ledger itself — the replay loop calls
    risk.apply_fill(order, fill.fill_price, fill.fee)
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, asdict
from pathlib import Path


DEFAULT_EXECUTION_CONFIG = {
    "ticker":           "AMD",
    "slippage_bps":     3.0,      # 3 bps = 0.03% adverse to order price
    "fee_bps":          1.0,      # 1 bp of notional per side
    "fee_flat":         0.0,      # fixed fee per trade (retail ≈ 0)
    "min_fee":          0.0,      # floor on fee
    "version":          "0.1.0",
}


@dataclass(frozen=True)
class Fill:
    fill_id:                  str
    ts_fill:                  str        # equal to order ts (bar close) for daily bars
    ts_order:                 str
    ticker:                   str
    side:                     str        # "buy" | "sell"
    qty:                      int
    order_price:              float      # bar-close price the order was cut at
    fill_price:               float      # order_price ± slippage
    slippage_bps:             float
    notional:                 float      # qty * fill_price
    fee:                      float
    decision_model_version:   str
    strategy_version:         str
    risk_version:             str
    execution_version:        str

    def to_json(self) -> str:
        return json.dumps(asdict(self))


def _fill_id(order) -> str:
    """Deterministic: unique per distinct order, stable across runs."""
    sig = f"{order.ts}|{order.ticker}|{order.side}|{order.qty}|{order.price:.6f}"
    return hashlib.sha256(sig.encode()).hexdigest()[:16]


class ExecutionAgent:
    def __init__(self, config: dict | None = None, journal_path=None):
        self.cfg = dict(DEFAULT_EXECUTION_CONFIG)
        if config:
            self.cfg.update(config)
        self.journal_path = Path(journal_path) if journal_path else None
        if self.journal_path:
            self.journal_path.parent.mkdir(parents=True, exist_ok=True)

    def execute(self, order) -> Fill:
        price  = float(order.price)
        slip   = self.cfg["slippage_bps"] / 10_000.0
        sign   = +1 if order.side == "buy" else -1          # buys fill worse (higher)
        fill_price = price * (1.0 + sign * slip)

        notional = order.qty * fill_price
        fee = max(
            self.cfg["min_fee"],
            self.cfg["fee_flat"] + notional * (self.cfg["fee_bps"] / 10_000.0),
        )

        f = Fill(
            fill_id=_fill_id(order),
            ts_fill=order.ts, ts_order=order.ts,
            ticker=order.ticker, side=order.side, qty=order.qty,
            order_price=price, fill_price=fill_price,
            slippage_bps=self.cfg["slippage_bps"],
            notional=notional, fee=fee,
            decision_model_version=order.decision_model_version,
            strategy_version=order.strategy_version,
            risk_version=order.risk_version,
            execution_version=self.cfg["version"],
        )
        self._journal(f)
        return f

    def _journal(self, fill: Fill) -> None:
        if self.journal_path:
            with self.journal_path.open("a") as f:
                f.write(fill.to_json() + "\n")


# --------------------------------------------------------------------------- #
#  Full pipeline: strategy → risk → execution
# --------------------------------------------------------------------------- #
def run_replay_pipeline(store, prevision, out_root="data/journal",
                        datasets_dir="data/datasets") -> Path:
    from datetime import datetime, timezone
    from agents.strategie import StrategyAgent, DEFAULT_STRATEGY_CONFIG
    from agents.prevision import train_prediction_distribution
    from agents.risk import RiskAgent, RiskOrder, Rejection

    dist = train_prediction_distribution(prevision, datasets_dir)
    p    = DEFAULT_STRATEGY_CONFIG["gating_percentile"]
    threshold = dist[f"abs_p{p}"]
    reference = dist["std"]

    run_id  = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(out_root) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    strategy  = StrategyAgent(
        threshold=threshold, reference_scale=reference,
        model_dir=prevision.model_dir,
        journal_path=run_dir / "decisions.jsonl",
    )
    risk      = RiskAgent(
        config={"conviction_cap": strategy.cfg["conviction_cap"]},
        journal_path=run_dir / "risk.jsonl",
    )
    execution = ExecutionAgent(journal_path=run_dir / "fills.jsonl")
    orders_path = run_dir / "orders.jsonl"

    n_orders = n_rejections = n_no_action = 0
    total_fees = 0.0
    total_slippage = 0.0

    for d in store.plan.replay:
        history = store.get_history_until(d)
        pred = prevision.predict_from_history(history)
        if pred is None:
            continue
        price = float(history["close"].iloc[-1])
        risk.mark_to_market(price)
        decision = strategy.decide(ts=d, pred_logret=pred, price=price)
        result   = risk.evaluate(decision)

        if isinstance(result, RiskOrder):
            n_orders += 1
            fill = execution.execute(result)
            risk.apply_fill(result, fill.fill_price, fee=fill.fee)
            total_fees += fill.fee
            total_slippage += abs(fill.fill_price - fill.order_price) * fill.qty
            with orders_path.open("a") as f:
                f.write(result.to_json() + "\n")
        elif isinstance(result, Rejection):
            n_rejections += 1
        else:
            n_no_action += 1

    snap = risk.snapshot()
    summary = {
        "run_id":               run_id,
        "n_decisions":          n_orders + n_rejections + n_no_action,
        "n_orders":             n_orders,
        "n_rejections":         n_rejections,
        "n_no_action":          n_no_action,
        "final_equity":         snap["equity"],
        "cash":                 snap["cash"],
        "position":             snap["position"],
        "peak_equity":          snap["peak_equity"],
        "halt_today":           snap["halt_today"],
        "halted_dd":            snap["halted_dd"],
        "total_fees":           round(total_fees, 4),
        "total_slippage_cost":  round(total_slippage, 4),
        "initial_capital":      risk.cfg["initial_capital"],
        "net_pnl":              round(snap["equity"] - risk.cfg["initial_capital"], 4),
        "threshold":            strategy.threshold,
        "reference_scale":      strategy.reference_scale,
        "model_version":        strategy.model_version,
        "strategy_version":     strategy.cfg["version"],
        "risk_version":         risk.cfg["version"],
        "execution_version":    execution.cfg["version"],
        "slippage_bps":         execution.cfg["slippage_bps"],
        "fee_bps":              execution.cfg["fee_bps"],
        "journal":              str(run_dir),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return run_dir


if __name__ == "__main__":
    import argparse
    from database import DataStore
    from agents.prevision import PrevisionAgent

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="data/models/prevision")
    ap.add_argument("--out",   default="data/journal")
    args = ap.parse_args()

    store     = DataStore()
    prevision = PrevisionAgent.load(args.model)
    run_dir   = run_replay_pipeline(store, prevision, out_root=args.out)
    print(f"\nrun dir → {run_dir}")