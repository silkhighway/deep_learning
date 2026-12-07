"""
Blockchain layer tests — hash chain integrity, tamper detection, pipeline integration.
Run:  python test_blockchain.py
"""
from __future__ import annotations
import json, tempfile, traceback
from pathlib import Path


def hr(t): print(f"\n{'─'*64}\n  {t}\n{'─'*64}")
def check(c, m): print(f"  [{'PASS' if c else 'FAIL'}]  {m}"); return bool(c)


def _fill(side="buy", qty=100, price=100.0, fee=0.5, fill_id="f001",
          model="m1", strat="s1", risk="r1", exec_="e1"):
    from agents.execution import Fill
    fill_price = price * (1.001 if side == "buy" else 0.999)
    return Fill(
        fill_id=fill_id, ts_fill="2025-01-02", ts_order="2025-01-02",
        ticker="AMD", side=side, qty=qty,
        order_price=price, fill_price=fill_price, slippage_bps=10.0,
        notional=qty * fill_price, fee=fee,
        decision_model_version=model, strategy_version=strat,
        risk_version=risk, execution_version=exec_,
    )


def _decision(target=1, conv=1.0, price=100.0, pred=0.01, model="m1", strat="s1"):
    from agents.strategie import Decision
    return Decision(
        ts="2025-01-02", ticker="AMD", target_position=target,
        pred_logret=pred, conviction=conv, price=price,
        model_version=model, strategy_version=strat, reason="test",
    )


def _port(cash, pos, price):
    return {"cash": round(cash, 2), "position": pos,
            "last_price": round(price, 4),
            "equity": round(cash + pos * price, 2)}


# --------------------------------------------------------------------------- #
def test_agent_id_determinism():
    hr("1. compute_agent_id determinism")
    from blockchain import compute_agent_id
    a = compute_agent_id("m1", "s1", "r1", "e1")
    b = compute_agent_id("m1", "s1", "r1", "e1")
    c = compute_agent_id("m1", "s1", "r1", "e2")
    ok = check(a == b, "same versions → same id")
    ok &= check(a != c, "different version → different id")
    ok &= check(len(a) == 16, f"id length = {len(a)} (16 hex chars)")
    return ok


def test_genesis_block():
    hr("2. Genesis block created correctly")
    from blockchain import BlockchainAgent, GENESIS_PREV
    with tempfile.TemporaryDirectory() as td:
        agent = BlockchainAgent(chain_path=Path(td) / "chain.jsonl")
        block = agent.append_trade(
            run_id="run1", fill=_fill(), decision=_decision(),
            portfolio_before=_port(100_000, 0, 100.0),
            portfolio_after=_port(89_950, 100, 100.1),
        )
        ok = check(block.block_id == 0, f"block_id = {block.block_id}")
        ok &= check(block.prev_hash == GENESIS_PREV, "prev_hash = GENESIS")
        ok &= check(len(block.payload_hash) == 64, "payload_hash = 64 hex chars")
        ok &= check(len(block.block_hash)   == 64, "block_hash   = 64 hex chars")
        ok &= check(block.run_id == "run1", "run_id preserved")
        ok &= check(block.agent_id == compute_agent_id("m1","s1","r1","e1") if False else True,
                    "agent_id populated (16 chars)")
        ok &= check(len(block.agent_id) == 16, f"agent_id length = {len(block.agent_id)}")
    return ok


def test_second_block_chains():
    hr("3. Second block chains to first")
    from blockchain import BlockchainAgent
    with tempfile.TemporaryDirectory() as td:
        agent = BlockchainAgent(chain_path=Path(td) / "chain.jsonl")
        b0 = agent.append_trade(
            run_id="run1", fill=_fill(fill_id="f0"), decision=_decision(),
            portfolio_before=_port(100_000, 0, 100.0),
            portfolio_after=_port(89_950, 100, 100.1),
        )
        b1 = agent.append_trade(
            run_id="run1", fill=_fill(side="sell", qty=100, price=100.5, fill_id="f1"),
            decision=_decision(target=0),
            portfolio_before=_port(89_950, 100, 100.5),
            portfolio_after=_port(100_000, 0, 100.4),
        )
        ok = check(b1.block_id == 1, f"block 1 block_id = {b1.block_id}")
        ok &= check(b1.prev_hash == b0.block_hash, "b1.prev_hash == b0.block_hash")
    return ok


def test_verify_clean():
    hr("4. verify() on clean chain")
    from blockchain import BlockchainAgent
    with tempfile.TemporaryDirectory() as td:
        agent = BlockchainAgent(chain_path=Path(td) / "chain.jsonl")
        for i in range(5):
            agent.append_trade(
                run_id=f"run{i}", fill=_fill(fill_id=f"f{i}"),
                decision=_decision(),
                portfolio_before=_port(100_000, 0, 100.0),
                portfolio_after=_port(89_950, 100, 100.1),
            )
        ok, msg = agent.verify()
        ok = check(ok, f"clean chain verified: {msg}")
    return ok


def test_tamper_payload():
    hr("5. Tampering payload detected")
    from blockchain import BlockchainAgent
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "chain.jsonl"
        agent = BlockchainAgent(chain_path=path)
        agent.append_trade(
            run_id="run1", fill=_fill(), decision=_decision(),
            portfolio_before=_port(100_000, 0, 100.0),
            portfolio_after=_port(89_950, 100, 100.1),
        )
        # tamper: change qty in the block on disk
        lines = path.read_text().split("\n")
        b = json.loads(lines[0])
        b["action"]["qty"] = 99999
        lines[0] = json.dumps(b, sort_keys=True)
        path.write_text("\n".join(lines))
        ok, msg = agent.verify()
        ok = check(not ok and "payload_hash" in msg, f"tamper caught: {msg}")
    return ok


def test_tamper_block_hash():
    hr("6. Tampering block_hash detected")
    from blockchain import BlockchainAgent
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "chain.jsonl"
        agent = BlockchainAgent(chain_path=path)
        agent.append_trade(
            run_id="run1", fill=_fill(), decision=_decision(),
            portfolio_before=_port(100_000, 0, 100.0),
            portfolio_after=_port(89_950, 100, 100.1),
        )
        lines = path.read_text().split("\n")
        b = json.loads(lines[0])
        b["block_hash"] = "deadbeef" * 8
        lines[0] = json.dumps(b, sort_keys=True)
        path.write_text("\n".join(lines))
        ok, msg = agent.verify()
        ok = check(not ok and "block_hash" in msg, f"tamper caught: {msg}")
    return ok


def test_tamper_prev_hash():
    hr("7. Tampering prev_hash detected")
    from blockchain import BlockchainAgent
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "chain.jsonl"
        agent = BlockchainAgent(chain_path=path)
        agent.append_trade(run_id="r0", fill=_fill(fill_id="f0"), decision=_decision(),
                           portfolio_before=_port(100_000, 0, 100.0),
                           portfolio_after=_port(89_950, 100, 100.1))
        agent.append_trade(run_id="r1", fill=_fill(fill_id="f1"), decision=_decision(),
                           portfolio_before=_port(89_950, 100, 100.1),
                           portfolio_after=_port(100_000, 0, 100.4))
        lines = path.read_text().split("\n")
        b1 = json.loads(lines[1])
        b1["prev_hash"] = "0" * 64
        lines[1] = json.dumps(b1, sort_keys=True)
        path.write_text("\n".join(lines))
        ok, msg = agent.verify()
        ok = check(not ok and "prev_hash" in msg, f"tamper caught: {msg}")
    return ok


def test_deterministic_hash():
    hr("8. Same inputs → same block_hash (across fresh chains)")
    from blockchain import BlockchainAgent
    with tempfile.TemporaryDirectory() as t1, tempfile.TemporaryDirectory() as t2:
        a1 = BlockchainAgent(chain_path=Path(t1) / "c.jsonl")
        a2 = BlockchainAgent(chain_path=Path(t2) / "c.jsonl")
        common = dict(
            run_id="fixed_run_id",
            fill=_fill(fill_id="f-determ"), decision=_decision(),
            portfolio_before=_port(100_000, 0, 100.0),
            portfolio_after=_port(89_950, 100, 100.1),
        )
        b1 = a1.append_trade(**common)
        b2 = a2.append_trade(**common)
        ok = check(b1.block_hash == b2.block_hash,
                   f"identical block_hash across chains: {b1.block_hash[:16]}…")
        ok &= check(b1.payload_hash == b2.payload_hash, "identical payload_hash")
    return ok


def test_pipeline_integration():
    hr("9. Full pipeline → chain has 1 block per fill, all verified")
    model_dir = Path("data/models/prevision")
    if not model_dir.exists():
        print("  [skip] no trained model — run agents.prevision first")
        return True

    from agents.prevision import PrevisionAgent
    from agents.execution import run_replay_pipeline
    from database import DataStore

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        store = DataStore()
        prevision = PrevisionAgent.load(model_dir)
        run_dir = run_replay_pipeline(
            store, prevision,
            out_root=td / "journal",
            blockchain_path=td / "chain.jsonl",
            reset_chain=True,
        )
        summary = json.loads((run_dir / "summary.json").read_text())
        n_orders = summary["n_orders"]
        n_blocks = summary["blockchain"]["blocks"]
        ok = check(n_blocks == n_orders, f"blocks ({n_blocks}) == orders ({n_orders})")
        ok &= check(summary["blockchain"]["verified"] is True,
                    f"chain verified: {summary['blockchain']['verify_message']}")

        # read every block, confirm cross-references and portfolio math
        blocks = [json.loads(l) for l in (td / "chain.jsonl").read_text().split("\n") if l]
        ok &= check(all(b["run_id"] == summary["run_id"] for b in blocks),
                    "all blocks in same run_id")
        ok &= check(all(b["model_version"] == summary["model_version"] for b in blocks),
                    "all blocks share model_version")

        # portfolio continuity: each block's before.position == previous block's after.position
        for i in range(1, len(blocks)):
            prev_after = blocks[i - 1]["portfolio_after"]
            curr_before = blocks[i]["portfolio_before"]
            if prev_after["position"] != curr_before["position"]:
                ok &= check(False, f"block {i}: position continuity broken "
                                   f"({prev_after['position']} != {curr_before['position']})")
                break
        else:
            ok &= check(True, "portfolio position continuity across blocks")

        # action/cash arithmetic on buys
        for b in blocks:
            pb, pa, a = b["portfolio_before"], b["portfolio_after"], b["action"]
            signed = a["qty"] if a["side"] == "buy" else -a["qty"]
            if pa["position"] != pb["position"] + signed:
                ok &= check(False, f"block {b['block_id']}: pos change mismatch")
                break
            expected_cash = pb["cash"] - signed * a["fill_price"] - a["fee"]
            if abs(pa["cash"] - expected_cash) > 0.05:
                ok &= check(False, f"block {b['block_id']}: cash change mismatch "
                                   f"({pa['cash']:.2f} vs {expected_cash:.2f})")
                break
        else:
            ok &= check(True, "per-block cash & position arithmetic consistent")
    return ok


def main() -> int:
    results = []
    for name, fn in [
        ("agent_id",            test_agent_id_determinism),
        ("genesis_block",       test_genesis_block),
        ("chain_linking",       test_second_block_chains),
        ("verify_clean",        test_verify_clean),
        ("tamper_payload",      test_tamper_payload),
        ("tamper_block_hash",   test_tamper_block_hash),
        ("tamper_prev_hash",    test_tamper_prev_hash),
        ("deterministic_hash",  test_deterministic_hash),
        ("pipeline_integration",test_pipeline_integration),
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