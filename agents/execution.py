"""
Execution agent — takes a RiskOrder, applies slippage + fees, emits a Fill,
and (via the caller) updates the risk ledger at the FILL price.

Also contains the full pipeline runner used by main.py:
    strategy → risk → execution → blockchain, over a date range.

Contract:
  - ExecutionAgent.execute(order) -> Fill   (deterministic)
  - Fill carries both order_price and fill_price so audits reconstruct slippage
  - ExecutionAgent never mutates the RiskAgent; the caller calls
    risk.apply_fill(order, fill.fill_price, fee=fill.fee)
  - run_pipeline_over_bars(store, prevision, from_date, to_date)
    drives the whole loop, restores risk ledger from the last chain block,
    marks each bar processed in replay_state, and returns (run_dir, summary).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, asdict
from datetime import date as _date, datetime, timezone
from pathlib import Path


DEFAULT_EXECUTION_CONFIG = {
    "ticker":       "AMD",
    "slippage_bps": 3.0,     # 3 bps = 0.03% adverse to order price
    "fee_bps":      1.0,     # 1 bp of notional per side
    "fee_flat":     0.0,
    "min_fee":      0.0,
    "version":      "0.1.0",
}


# --------------------------------------------------------------------------- #
#  Fill record
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Fill:
    fill_id:                str
    ts_fill:                str
    ts_order:               str
    ticker:                 str
    side:                   str        # "buy" | "sell"
    qty:                    int
    order_price:            float
    fill_price:             float
    slippage_bps:           float
    notional:               float
    fee:                    float
    decision_model_version: str
    strategy_version:       str
    risk_version:           str
    execution_version:      str

    def to_json(self) -> str:
        return json.dumps(asdict(self))


def _fill_id(order) -> str:
    """Deterministic: unique per distinct order, stable across runs."""
    sig = f"{order.ts}|{order.ticker}|{order.side}|{order.qty}|{order.price:.6f}"
    return hashlib.sha256(sig.encode()).hexdigest()[:16]


# --------------------------------------------------------------------------- #
#  ExecutionAgent
# --------------------------------------------------------------------------- #
class ExecutionAgent:
    def __init__(self, config: dict | None = None, journal_path=None):
        self.cfg = dict(DEFAULT_EXECUTION_CONFIG)
        if config:
            self.cfg.update(config)
        self.journal_path = Path(journal_path) if journal_path else None
        if self.journal_path:
            self.journal_path.parent.mkdir(parents=True, exist_ok=True)

    def execute(self, order) -> Fill:
        price = float(order.price)
        slip  = self.cfg["slippage_bps"] / 10_000.0
        sign  = +1 if order.side == "buy" else -1        # buys fill worse (higher)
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
#  Pipeline: strategy → risk → execution → blockchain, over a date range
# --------------------------------------------------------------------------- #
def run_pipeline_over_bars(store, prevision, from_date: str, to_date: str, *,
                           out_root="data/journal",
                           blockchain_path="data/blockchain/chain.jsonl",
                           datasets_dir="data/datasets",
                           initial_capital=100_000.0):
    """
    Process every bar in [from_date, to_date] through the full pipeline.
    Marks each bar processed via store.mark_processed().
    Restores RiskAgent ledger from the last chain block (if any) so live
    restarts pick up exactly where they left off.

    Returns (run_dir, summary_dict).
    """
    from agents.strategie import StrategyAgent, DEFAULT_STRATEGY_CONFIG
    from agents.prevision import train_prediction_distribution
    from agents.risk import RiskAgent, RiskOrder, Rejection
    from blockchain import BlockchainAgent

    # ---- calibrate threshold from train prediction distribution
    dist = train_prediction_distribution(prevision, datasets_dir)
    p    = DEFAULT_STRATEGY_CONFIG["gating_percentile"]
    threshold = dist[f"abs_p{p}"]
    reference = dist["std"]

    # ---- run dir
    run_id  = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(out_root) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    orders_path = run_dir / "orders.jsonl"

    # ---- agents
    strategy = StrategyAgent(
        threshold=threshold, reference_scale=reference,
        model_dir=prevision.model_dir,
        journal_path=run_dir / "decisions.jsonl")
    risk = RiskAgent(
        config={"conviction_cap": strategy.cfg["conviction_cap"],
                "initial_capital": initial_capital},
        journal_path=run_dir / "risk.jsonl")
    execution  = ExecutionAgent(journal_path=run_dir / "fills.jsonl")
    blockchain = BlockchainAgent(chain_path=blockchain_path)

    # ---- restore risk ledger from chain (live restart continuity)
    blocks = blockchain._all_blocks()
    if blocks:
        pf = blocks[-1]["portfolio_after"]
        risk.cash         = float(pf["cash"])
        risk.position     = int(pf["position"])
        risk.last_price   = float(pf["last_price"])
        risk.peak_equity  = max(float(b["portfolio_after"]["equity"]) for b in blocks)
        risk.day_start_eq = risk._equity()

    # ---- iterate pending bars
    dates_in_range = [d for d in store.all_dates() if from_date <= d <= to_date]
    n_orders = n_rejections = n_no_action = 0
    total_fees = total_slippage = 0.0
    first_block_id = last_block_id = None

    for d in dates_in_range:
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
            before = risk.portfolio_snapshot()
            fill   = execution.execute(result)
            risk.apply_fill(result, fill.fill_price, fee=fill.fee)
            after  = risk.portfolio_snapshot()
            block  = blockchain.append_trade(
                run_id=run_id, fill=fill, decision=decision,
                portfolio_before=before, portfolio_after=after)
            with orders_path.open("a") as f:
                f.write(result.to_json() + "\n")
            if first_block_id is None:
                first_block_id = block.block_id
            last_block_id = block.block_id
            total_fees     += fill.fee
            total_slippage += abs(fill.fill_price - fill.order_price) * fill.qty
        elif isinstance(result, Rejection):
            n_rejections += 1
        else:
            n_no_action += 1

        store.mark_processed(_date.fromisoformat(d))

    # ---- verify + summarize
    chain_ok, chain_msg = blockchain.verify()
    snap  = risk.snapshot()
    stats = blockchain.stats()
    summary = {
        "run_id":              run_id,
        "from_date":           from_date,
        "to_date":             to_date,
        "n_bars_in_range":     len(dates_in_range),
        "n_orders":            n_orders,
        "n_rejections":        n_rejections,
        "n_no_action":         n_no_action,
        "final_equity":        snap["equity"],
        "cash":                snap["cash"],
        "position":            snap["position"],
        "peak_equity":         snap["peak_equity"],
        "halt_today":          snap["halt_today"],
        "halted_dd":           snap["halted_dd"],
        "total_fees":          round(total_fees, 4),
        "total_slippage_cost": round(total_slippage, 4),
        "initial_capital":     initial_capital,
        "net_pnl":             round(snap["equity"] - initial_capital, 4),
        "threshold":           strategy.threshold,
        "reference_scale":     strategy.reference_scale,
        "model_version":       strategy.model_version,
        "strategy_version":    strategy.cfg["version"],
        "risk_version":        risk.cfg["version"],
        "execution_version":   execution.cfg["version"],
        "slippage_bps":        execution.cfg["slippage_bps"],
        "fee_bps":             execution.cfg["fee_bps"],
        "blockchain": {
            "chain_path":     str(blockchain_path),
            "verified":       chain_ok,
            "verify_message": chain_msg,
            "blocks":         stats.get("blocks", 0),
            "first_block_id": first_block_id,
            "last_block_id":  last_block_id,
            "n_new_blocks":   n_orders,
            "genesis_hash":   stats.get("genesis_hash"),
            "head_hash":      stats.get("head_hash"),
            "runs":           stats.get("runs", []),
            "agent_ids":      stats.get("agent_ids", []),
        },
        "journal": str(run_dir),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return run_dir, summary


# --------------------------------------------------------------------------- #
#  Backward-compat wrapper — full replay over store.plan.replay
# --------------------------------------------------------------------------- #
def run_replay_pipeline(store, prevision, out_root="data/journal",
                        datasets_dir="data/datasets",
                        blockchain_path="data/blockchain/chain.jsonl",
                        reset_chain=False):
    if reset_chain:
        Path(blockchain_path).unlink(missing_ok=True)
    bars = store.plan.replay
    if not bars:
        print("[pipeline] no replay bars to process")
        run_dir = Path(out_root) / "empty"
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir
    run_dir, _ = run_pipeline_over_bars(
        store, prevision, bars[0], bars[-1],
        out_root=out_root, datasets_dir=datasets_dir,
        blockchain_path=blockchain_path)
    return run_dir


# --------------------------------------------------------------------------- #
#  CLI
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import argparse
    from database import DataStore
    from agents.prevision import PrevisionAgent

    ap = argparse.ArgumentParser()
    ap.add_argument("--model",       default="data/models/prevision")
    ap.add_argument("--out",         default="data/journal")
    ap.add_argument("--chain",       default="data/blockchain/chain.jsonl")
    ap.add_argument("--reset-chain", action="store_true",
                    help="wipe chain before replay (dev only)")
    args = ap.parse_args()

    store     = DataStore()
    prevision = PrevisionAgent.load(args.model)
    run_dir   = run_replay_pipeline(
        store, prevision, out_root=args.out,
        blockchain_path=args.chain, reset_chain=args.reset_chain,
    )
    print(f"\nrun dir → {run_dir}")
