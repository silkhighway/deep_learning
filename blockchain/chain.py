"""
Local hash chain — one block per executed trade.

Every block commits the fields an auditor would need to reconstruct
the decision:
    - WHEN            timestamp, run_id
    - WHO             agent_id (sha256 of the 4 versions)
    - WHY             signal = {pred_logret, target_position, conviction, reason}
    - WHAT            action = {side, qty, fill_price, order_price, notional, fee, fill_id}
    - STATE           portfolio_before, portfolio_after
    - INTEGRITY       prev_hash, payload_hash, block_hash

Hash scheme:
    payload_hash = sha256(canonical_json(block_sans_hash_fields))
    block_hash   = sha256(prev_hash + "|" + payload_hash)

Tampering any field breaks payload_hash; tampering a block_hash breaks
the next block's prev_hash link; reordering or deleting breaks block_id.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, asdict
from pathlib import Path


GENESIS_PREV       = "0" * 64
BLOCKCHAIN_VERSION = "0.1.0"


# --------------------------------------------------------------------------- #
#  Hashing
# --------------------------------------------------------------------------- #
def _canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def _sha256_hex(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def compute_agent_id(model_v: str, strategy_v: str,
                     risk_v: str, execution_v: str) -> str:
    """Deterministic 16-hex-char id for the full decision stack."""
    return _sha256_hex(f"{model_v}|{strategy_v}|{risk_v}|{execution_v}")[:16]


def _payload_for_hash(block: dict) -> dict:
    return {k: v for k, v in block.items()
            if k not in ("prev_hash", "payload_hash", "block_hash")}


def compute_payload_hash(block: dict) -> str:
    return _sha256_hex(_canonical(_payload_for_hash(block)))


def compute_block_hash(prev_hash: str, payload_hash: str) -> str:
    return _sha256_hex(f"{prev_hash}|{payload_hash}")


# --------------------------------------------------------------------------- #
#  Block
# --------------------------------------------------------------------------- #
@dataclass
class TradeBlock:
    block_id: int
    timestamp: str
    run_id: str
    ticker: str
    agent_id: str
    signal: dict
    action: dict
    portfolio_before: dict
    portfolio_after: dict
    model_version: str
    strategy_version: str
    risk_version: str
    execution_version: str
    blockchain_version: str
    prev_hash: str
    payload_hash: str
    block_hash: str


# --------------------------------------------------------------------------- #
#  Agent
# --------------------------------------------------------------------------- #
class BlockchainAgent:
    def __init__(self, chain_path="data/blockchain/chain.jsonl", ticker="AMD"):
        self.chain_path = Path(chain_path)
        self.ticker = ticker
        self.chain_path.parent.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- helpers
    def _last_block(self) -> dict | None:
        if not self.chain_path.exists():
            return None
        lines = [l for l in self.chain_path.read_text().strip().split("\n") if l]
        if not lines:
            return None
        return json.loads(lines[-1])

    def _all_blocks(self) -> list[dict]:
        if not self.chain_path.exists():
            return []
        lines = [l for l in self.chain_path.read_text().strip().split("\n") if l]
        return [json.loads(l) for l in lines]

    # ---------------------------------------------------------------- append
    def append_trade(self, *, run_id: str, fill, decision,
                     portfolio_before: dict, portfolio_after: dict) -> TradeBlock:
        prev = self._last_block()
        block_id  = (prev["block_id"] + 1) if prev else 0
        prev_hash = prev["block_hash"] if prev else GENESIS_PREV

        agent_id = compute_agent_id(
            fill.decision_model_version, fill.strategy_version,
            fill.risk_version, fill.execution_version,
        )

        signal = {
            "pred_logret":     round(float(decision.pred_logret), 6),
            "target_position": int(decision.target_position),
            "conviction":      round(float(decision.conviction), 4),
            "reason":          str(decision.reason),
        }
        action = {
            "side":        fill.side,
            "qty":         int(fill.qty),
            "order_price": round(float(fill.order_price), 4),
            "fill_price":  round(float(fill.fill_price), 4),
            "notional":    round(float(fill.notional), 2),
            "fee":         round(float(fill.fee), 4),
            "slippage_bps": round(float(fill.slippage_bps), 2),
            "fill_id":     fill.fill_id,
        }

        partial = {
            "block_id":           block_id,
            "timestamp":          fill.ts_fill,
            "run_id":             run_id,
            "ticker":             self.ticker,
            "agent_id":           agent_id,
            "signal":             signal,
            "action":             action,
            "portfolio_before":   portfolio_before,
            "portfolio_after":    portfolio_after,
            "model_version":      fill.decision_model_version,
            "strategy_version":   fill.strategy_version,
            "risk_version":       fill.risk_version,
            "execution_version":  fill.execution_version,
            "blockchain_version": BLOCKCHAIN_VERSION,
        }
        payload_hash = compute_payload_hash(partial)
        block_hash   = compute_block_hash(prev_hash, payload_hash)

        block = TradeBlock(
            **partial,
            prev_hash=prev_hash,
            payload_hash=payload_hash,
            block_hash=block_hash,
        )
        with self.chain_path.open("a") as f:
            f.write(json.dumps(asdict(block), sort_keys=True) + "\n")
        return block

    # ---------------------------------------------------------------- verify
    def verify(self) -> tuple[bool, str]:
        blocks = self._all_blocks()
        if not blocks:
            return True, "empty chain"

        expected_prev = GENESIS_PREV
        for i, b in enumerate(blocks):
            if b["block_id"] != i:
                return False, f"block {i}: block_id={b['block_id']} (expected {i})"
            if b["prev_hash"] != expected_prev:
                return False, f"block {i}: prev_hash mismatch"
            if compute_payload_hash(b) != b["payload_hash"]:
                return False, f"block {i}: payload_hash mismatch (payload tampered)"
            if compute_block_hash(b["prev_hash"], b["payload_hash"]) != b["block_hash"]:
                return False, f"block {i}: block_hash mismatch (hash tampered)"
            expected_prev = b["block_hash"]
        return True, f"{len(blocks)} blocks OK"

    # ---------------------------------------------------------------- stats
    def stats(self) -> dict:
        blocks = self._all_blocks()
        if not blocks:
            return {"blocks": 0, "chain_path": str(self.chain_path)}
        return {
            "blocks":       len(blocks),
            "chain_path":   str(self.chain_path),
            "genesis_hash": blocks[0]["block_hash"],
            "head_hash":    blocks[-1]["block_hash"],
            "runs":         sorted({b["run_id"] for b in blocks}),
            "agent_ids":    sorted({b["agent_id"] for b in blocks}),
        }


# --------------------------------------------------------------------------- #
#  CLI
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import argparse, sys

    ap = argparse.ArgumentParser()
    ap.add_argument("--chain",  default="data/blockchain/chain.jsonl")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--stats",  action="store_true")
    ap.add_argument("--dump",   type=int, default=0, metavar="N",
                    help="dump first N blocks")
    ap.add_argument("--reset",  action="store_true")
    args = ap.parse_args()

    agent = BlockchainAgent(chain_path=args.chain)

    if args.reset:
        Path(args.chain).unlink(missing_ok=True)
        print(f"reset chain → {args.chain}")

    if args.verify:
        ok, msg = agent.verify()
        print(f"verify: {'OK' if ok else 'FAILED'} — {msg}")
        if not ok:
            sys.exit(1)

    if args.stats:
        print(json.dumps(agent.stats(), indent=2))

    if args.dump > 0:
        for b in agent._all_blocks()[:args.dump]:
            print(json.dumps(b, indent=2, sort_keys=True))