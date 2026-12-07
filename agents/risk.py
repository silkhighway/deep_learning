"""
Risk manager — converts a Strategy Decision into an approved RiskOrder,
or a Rejection. Owns the paper ledger (position, cash, equity, drawdown).

Contract:
  - evaluate(decision)   -> RiskOrder | Rejection | None (no action needed)
  - apply_fill(order, px) updates the ledger (called by replay or executer)
  - mark_to_market(px)   updates last_price (called each bar, before evaluate)
  - on_new_day(ts)       rolls the day boundary (called automatically by evaluate)

Never writes trades to the DB. Never inspects predictions beyond what the
strategy already put in the Decision. Deterministic given the same inputs.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional


DEFAULT_RISK_CONFIG = {
    "ticker":                      "AMD",
    "initial_capital":             100_000.0,
    "max_position_notional_pct":   0.20,     # 20% of equity per position
    "min_trade_notional":          500.0,
    "min_conviction":              0.5,
    "conviction_cap":              3.0,      # must match strategy cap
    "max_daily_loss_pct":          0.02,     # -2% intraday → halt + flatten
    "max_drawdown_pct":            0.10,     # -10% from peak → halt + flatten
    "flatten_on_daily_loss":       True,
    "flatten_on_drawdown":         True,
    "version":                     "0.1.0",
}


# --------------------------------------------------------------------------- #
#  Records
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RiskOrder:
    ts:                  str
    ticker:              str
    side:                str        # "buy" | "sell"
    qty:                 int        # always positive
    price:               float
    notional:            float
    current_position:    int
    new_position:        int
    target_position:     int
    conviction:          float
    reason:              str
    decision_model_version:    str
    strategy_version:          str
    risk_version:              str

    def to_json(self) -> str:
        return json.dumps(asdict(self))


@dataclass(frozen=True)
class Rejection:
    ts:                       str
    ticker:                   str
    target_position:          int
    current_position:         int
    price:                    float
    conviction:               float
    reason:                   str
    decision_model_version:   str
    strategy_version:         str
    risk_version:             str

    def to_json(self) -> str:
        return json.dumps(asdict(self))


# --------------------------------------------------------------------------- #
#  Risk agent
# --------------------------------------------------------------------------- #
class RiskAgent:
    def __init__(self, config: dict | None = None, journal_path=None):
        self.cfg = dict(DEFAULT_RISK_CONFIG)
        if config:
            self.cfg.update(config)

        self.cash          = float(self.cfg["initial_capital"])
        self.position      = 0
        self.last_price    = 0.0
        self.peak_equity   = float(self.cfg["initial_capital"])
        self.day_start_eq  = float(self.cfg["initial_capital"])
        self._current_day  = None
        self.halt_today    = False
        self.halted_dd     = False

        self.journal_path = Path(journal_path) if journal_path else None
        if self.journal_path:
            self.journal_path.parent.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------- ledger
    def _equity(self) -> float:
        return self.cash + self.position * self.last_price

    def mark_to_market(self, price: float) -> None:
        self.last_price = float(price)

    def apply_fill(self, order, fill_price: float, fee: float = 0.0) -> None:
        signed = order.qty if order.side == "buy" else -order.qty
        self.position   += signed
        self.cash       -= signed * float(fill_price)
        self.cash       -= float(fee)               # ← new line
        self.last_price  = float(fill_price)
        eq = self._equity()
        if eq > self.peak_equity:
            self.peak_equity = eq

    # -------------------------------------------------------------- day roll
    def _roll_day(self, ts: str) -> None:
        d = ts[:10]
        if d != self._current_day:
            self._current_day = d
            self.day_start_eq = self._equity()
            self.halt_today   = False

    # -------------------------------------------------------------- evaluate
    def evaluate(self, decision) -> Optional[RiskOrder | Rejection]:
        self._roll_day(decision.ts)
        eq = self._equity()
        price = decision.price if decision.price > 0 else self.last_price

        # --- drawdown halt ----------------------------------------------
        if not self.halted_dd:
            if self.peak_equity > 0 and (self.peak_equity - eq) / self.peak_equity >= self.cfg["max_drawdown_pct"]:
                self.halted_dd = True
        if self.halted_dd:
            if self.position != 0 and self.cfg["flatten_on_drawdown"]:
                return self._close_all(decision, "drawdown_halt_flatten")
            return self._reject(decision, "drawdown_halt")

        # --- daily loss halt --------------------------------------------
        if not self.halt_today and self.day_start_eq > 0:
            if (self.day_start_eq - eq) / self.day_start_eq >= self.cfg["max_daily_loss_pct"]:
                self.halt_today = True
        if self.halt_today:
            if self.position != 0 and self.cfg["flatten_on_daily_loss"]:
                return self._close_all(decision, "daily_loss_halt_flatten")
            return self._reject(decision, "daily_loss_halt")

        # --- conviction gate --------------------------------------------
        # --- already at target → no action (must come before conviction gate)
        if decision.target_position == 0 and self.position == 0:
            return None
        if decision.target_position == 1 and self.position > 0:
            # will be re-checked by sizing block below (delta may still be non-zero)
            pass
        # (symmetry for short is handled by the delta computation)

        # --- conviction gate --------------------------------------------
        if decision.conviction < self.cfg["min_conviction"]:
            if decision.target_position == 0 and self.position != 0:
                return self._close_all(decision, "low_conviction_exit")
            return self._reject(decision, "below_min_conviction")

        # --- flat intent (position != 0 here) ---------------------------
        if decision.target_position == 0:
            return self._close_all(decision, "strategy_flat")

        # --- flat intent ------------------------------------------------
        if decision.target_position == 0:
            if self.position == 0:
                return None
            return self._close_all(decision, "strategy_flat")

        # --- sizing -----------------------------------------------------
        weight = min(decision.conviction / self.cfg["conviction_cap"], 1.0)
        target_notional = decision.target_position * eq * self.cfg["max_position_notional_pct"] * weight
        target_shares   = int(target_notional / price)
        delta           = target_shares - self.position

        if delta == 0:
            return None

        delta_notional = abs(delta) * price
        if delta_notional < self.cfg["min_trade_notional"]:
            return self._reject(decision, f"below_min_notional ({delta_notional:.0f})")

        order = RiskOrder(
            ts=decision.ts, ticker=self.cfg["ticker"],
            side="buy" if delta > 0 else "sell",
            qty=abs(delta), price=price, notional=delta_notional,
            current_position=self.position, new_position=target_shares,
            target_position=decision.target_position,
            conviction=decision.conviction,
            reason=f"target_{decision.target_position:+d} conv={decision.conviction:.2f} w={weight:.2f}",
            decision_model_version=decision.model_version,
            strategy_version=decision.strategy_version,
            risk_version=self.cfg["version"],
        )
        self._journal(order)
        return order

    # -------------------------------------------------------------- helpers
    def _close_all(self, decision, reason: str) -> RiskOrder | None:
        if self.position == 0:
            return None
        qty  = abs(self.position)
        side = "sell" if self.position > 0 else "buy"
        price = decision.price if decision.price > 0 else self.last_price
        order = RiskOrder(
            ts=decision.ts, ticker=self.cfg["ticker"], side=side,
            qty=qty, price=price, notional=qty * price,
            current_position=self.position, new_position=0,
            target_position=0, conviction=decision.conviction,
            reason=reason,
            decision_model_version=decision.model_version,
            strategy_version=decision.strategy_version,
            risk_version=self.cfg["version"],
        )
        self._journal(order)
        return order

    def _reject(self, decision, reason: str) -> Rejection:
        r = Rejection(
            ts=decision.ts, ticker=self.cfg["ticker"],
            target_position=decision.target_position,
            current_position=self.position,
            price=decision.price, conviction=decision.conviction,
            reason=reason,
            decision_model_version=decision.model_version,
            strategy_version=decision.strategy_version,
            risk_version=self.cfg["version"],
        )
        self._journal(r)
        return r

    def _journal(self, record) -> None:
        if self.journal_path:
            with self.journal_path.open("a") as f:
                f.write(record.to_json() + "\n")

    def snapshot(self) -> dict:
        return {
            "cash":           round(self.cash, 2),
            "position":       self.position,
            "last_price":     self.last_price,
            "equity":         round(self._equity(), 2),
            "peak_equity":    round(self.peak_equity, 2),
            "day_start_eq":   round(self.day_start_eq, 2),
            "halt_today":     self.halt_today,
            "halted_dd":      self.halted_dd,
        }

    def portfolio_snapshot(self) -> dict:
        """Compact portfolio state — used for blockchain records."""
        return {
            "cash":       round(self.cash, 2),
            "position":   int(self.position),
            "last_price": round(self.last_price, 4),
            "equity":     round(self._equity(), 2),
        }

# --------------------------------------------------------------------------- #
#  Replay: strategy → risk, journal both streams
# --------------------------------------------------------------------------- #
def run_replay_with_risk(store, prevision, out_root="data/journal",
                         datasets_dir="data/datasets") -> Path:
    from datetime import datetime, timezone
    from agents.strategie import (
        StrategyAgent, DEFAULT_STRATEGY_CONFIG,
    )
    from agents.prevision import train_prediction_distribution

    dist = train_prediction_distribution(prevision, datasets_dir)
    p    = DEFAULT_STRATEGY_CONFIG["gating_percentile"]
    threshold = dist[f"abs_p{p}"]
    reference = dist["std"]

    run_id  = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(out_root) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    strategy = StrategyAgent(
        threshold=threshold, reference_scale=reference,
        model_dir=prevision.model_dir,
        journal_path=run_dir / "decisions.jsonl",
    )
    risk = RiskAgent(
        config={"conviction_cap": strategy.cfg["conviction_cap"]},
        journal_path=run_dir / "risk.jsonl",
    )

    # separate log of approved orders (subset of risk.jsonl)
    orders_path = run_dir / "orders.jsonl"
    n_orders = n_rejections = n_no_action = 0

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
            risk.apply_fill(result, price)
            with orders_path.open("a") as f:
                f.write(result.to_json() + "\n")
        elif isinstance(result, Rejection):
            n_rejections += 1
        else:
            n_no_action += 1

    snap = risk.snapshot()
    summary = {
        "run_id":            run_id,
        "n_decisions":       n_orders + n_rejections + n_no_action,
        "n_orders":          n_orders,
        "n_rejections":      n_rejections,
        "n_no_action":       n_no_action,
        "final_equity":      snap["equity"],
        "cash":              snap["cash"],
        "position":          snap["position"],
        "peak_equity":       snap["peak_equity"],
        "halt_today":        snap["halt_today"],
        "halted_dd":         snap["halted_dd"],
        "threshold":         strategy.threshold,
        "reference_scale":   strategy.reference_scale,
        "model_version":     strategy.model_version,
        "strategy_version":  strategy.cfg["version"],
        "risk_version":      risk.cfg["version"],
        "journal":           str(run_dir),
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
    run_dir   = run_replay_with_risk(store, prevision, out_root=args.out)
    print(f"\nrun dir → {run_dir}")