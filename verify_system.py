"""
verify_system.py — cross-layer consistency audit of the whole engine.

Individual tests (test_*.py) prove each layer respects its contract.
This proves the layers compose: chain ↔ journals ↔ summary ↔ cursor ↔ DB
all agree on the same story.

Run:  python verify_system.py
Exit: 0 if coherent, 1 if broken.
"""
from __future__ import annotations

import json
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path

from database import config
from blockchain import compute_payload_hash, compute_block_hash


CHAIN   = Path("data/blockchain/chain.jsonl")
JOURN   = Path("data/journal")
DB_PATH = config.DB_PATH


@dataclass
class Check:
    name: str
    ok: bool
    detail: str


def _read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l]


def _all_journals() -> list[tuple[Path, dict]]:
    """Every (run_dir, summary_dict) under JOURN, newest last."""
    if not JOURN.exists():
        return []
    out = []
    for d in sorted(JOURN.iterdir()):
        if not d.is_dir():
            continue
        sp = d / "summary.json"
        if sp.exists():
            out.append((d, json.loads(sp.read_text())))
    return out


def audit() -> list[Check]:
    checks: list[Check] = []

    # ---- 1. chain exists and has blocks
    blocks = _read_jsonl(CHAIN)
    checks.append(Check(
        "chain exists and has blocks",
        CHAIN.exists() and len(blocks) > 0,
        f"{len(blocks)} blocks at {CHAIN}",
    ))
    if not blocks:
        return checks

    # ---- 2. hash integrity (recompute every hash from stored fields)
    bad = []
    for b in blocks:
        if compute_payload_hash(b) != b["payload_hash"]:
            bad.append(b["block_id"])
        elif compute_block_hash(b["prev_hash"], b["payload_hash"]) != b["block_hash"]:
            bad.append(b["block_id"])
    checks.append(Check(
        "hash integrity (payload + block re-derived)",
        not bad,
        "all hashes reproduce" if not bad else f"tampered blocks: {bad}",
    ))

    # ---- 3. chain ordering and prev_hash links
    issues = []
    prev = "0" * 64
    for i, b in enumerate(blocks):
        if b["block_id"] != i:
            issues.append(f"block {i}: id={b['block_id']}")
        if b["prev_hash"] != prev:
            issues.append(f"block {i}: prev_hash mismatch")
        prev = b["block_hash"]
    checks.append(Check(
        "chain ordering + prev_hash links",
        not issues,
        "OK" if not issues else "; ".join(issues[:3]),
    ))

    # ---- 4. picks the run summary the chain belongs to
    runs = {b["run_id"] for b in blocks}
    journals = _all_journals()
    matching = [(d, s) for d, s in journals if s.get("run_id") in runs]
    if not matching:
        checks.append(Check(
            "chain maps to a journal run",
            False, f"chain runs={runs}, journals present={[s.get('run_id') for _, s in journals]}",
        ))
        return checks
    run_dir, summary = matching[-1]
    checks.append(Check(
        "chain maps to a journal run",
        True, f"run_id={summary['run_id']} at {run_dir.name}",
    ))

    # ---- 5. fills ↔ blocks (every block points to a real fill)
    fills = _read_jsonl(run_dir / "fills.jsonl")
    fill_by_id = {f["fill_id"]: f for f in fills}
    missing = [b["block_id"] for b in blocks
               if b["action"]["fill_id"] not in fill_by_id]
    checks.append(Check(
        "every block has a matching fill",
        not missing,
        f"{len(fills)} fills, {len(blocks)} blocks" if not missing
        else f"blocks missing fills: {missing[:5]}",
    ))

    # ---- 6. fill fields match what block recorded
    mismatched = []
    for b in blocks:
        f = fill_by_id.get(b["action"]["fill_id"])
        if not f:
            continue
        if (f["side"] != b["action"]["side"]
                or f["qty"] != b["action"]["qty"]
                or abs(f["fill_price"] - b["action"]["fill_price"]) > 1e-4
                or abs(f["fee"] - b["action"]["fee"]) > 1e-4):
            mismatched.append(b["block_id"])
    checks.append(Check(
        "fill fields match block action fields",
        not mismatched,
        "all match" if not mismatched else f"mismatch at blocks: {mismatched[:5]}",
    ))

    # ---- 7. orders ↔ fills (one fill per order)
    orders = _read_jsonl(run_dir / "orders.jsonl")
    checks.append(Check(
        "orders.count == fills.count",
        len(orders) == len(fills),
        f"orders={len(orders)} fills={len(fills)}",
    ))

    # ---- 8. block count matches summary
    checks.append(Check(
        "summary.n_orders == chain blocks in this run",
        summary.get("n_orders") == len(blocks),
        f"summary.n_orders={summary.get('n_orders')}, blocks={len(blocks)}",
    ))

    # ---- 9. per-block arithmetic (ledger identity)
    bad = []
    for b in blocks:
        pb, pa, a = b["portfolio_before"], b["portfolio_after"], b["action"]
        signed = a["qty"] if a["side"] == "buy" else -a["qty"]
        if pa["position"] != pb["position"] + signed:
            bad.append(f"block {b['block_id']}: pos")
            continue
        expected_cash = pb["cash"] - signed * a["fill_price"] - a["fee"]
        if abs(pa["cash"] - expected_cash) > 0.05:
            bad.append(f"block {b['block_id']}: cash")
            continue
        if abs(pa["equity"] - (pa["cash"] + pa["position"] * pa["last_price"])) > 0.05:
            bad.append(f"block {b['block_id']}: equity identity")
    checks.append(Check(
        "per-block ledger arithmetic",
        not bad,
        "consistent" if not bad else "; ".join(bad[:3]),
    ))

    # ---- 10. portfolio continuity across blocks
    bad = []
    for i in range(1, len(blocks)):
        if blocks[i]["portfolio_before"]["position"] != blocks[i-1]["portfolio_after"]["position"]:
            bad.append(i)
    checks.append(Check(
        "portfolio position continuity across blocks",
        not bad,
        "continuous" if not bad else f"breaks at blocks: {bad[:5]}",
    ))

    # ---- 11. summary final equity == last block's equity
    last_eq = blocks[-1]["portfolio_after"]["equity"]
    checks.append(Check(
        "summary.final_equity == last block equity",
        abs(summary.get("final_equity", -1) - last_eq) < 0.01,
        f"summary={summary.get('final_equity')}, last_block={last_eq}",
    ))

    # ---- 12. net_pnl reconciles with initial capital
    exp_pnl = round(last_eq - summary.get("initial_capital", 100_000.0), 2)
    checks.append(Check(
        "summary.net_pnl == final_equity - initial_capital",
        abs(summary.get("net_pnl", 0) - exp_pnl) < 0.02,
        f"summary={summary.get('net_pnl')}, expected={exp_pnl}",
    ))

    # ---- 13. cursor at last DB bar (when summary says up-to-date)
    last_db_bar = None
    cursor      = None
    if DB_PATH.exists():
        with sqlite3.connect(DB_PATH) as c:
            r = c.execute("SELECT MAX(date) FROM prices WHERE ticker=?",
                          (config.TICKER,)).fetchone()
            last_db_bar = r[0] if r else None
            r = c.execute("SELECT last_processed_date FROM replay_state WHERE ticker=?",
                          (config.TICKER,)).fetchone()
            cursor = r[0] if r else None
    checks.append(Check(
        "cursor == last bar in DB (replay fully processed)",
        cursor is not None and cursor == last_db_bar,
        f"cursor={cursor}, last_db_bar={last_db_bar}",
    ))

    return checks


def main() -> int:
    print(f"\n{'═' * 72}")
    print(f"  SYSTEM AUDIT  —  {CHAIN}")
    print(f"{'═' * 72}\n")
    try:
        checks = audit()
    except Exception as e:
        print(f"  [FAIL]  audit crashed: {e}")
        return 1

    width = max(len(c.name) for c in checks) + 2
    for c in checks:
        tag = "PASS" if c.ok else "FAIL"
        print(f"  [{tag}]  {c.name:<{width}}  {c.detail}")
    print()
    n_pass = sum(c.ok for c in checks)
    n_fail = len(checks) - n_pass
    print(f"{'─' * 72}")
    print(f"  {n_pass} passed  /  {n_fail} failed  /  {len(checks)} total")
    if n_fail == 0:
        print("  ✔ system is internally coherent")
    else:
        print("  ✘ system has incoherent pieces — see FAIL rows above")
    print(f"{'─' * 72}\n")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())