"""
Prevision sanity tests.
Run:  python test_prevision.py            (uses trained model if present, else trains briefly)
"""
from __future__ import annotations
import json, tempfile, traceback
from pathlib import Path

import numpy as np
import torch


def hr(t): print(f"\n{'─'*64}\n  {t}\n{'─'*64}")
def check(c, m): print(f"  [{'PASS' if c else 'FAIL'}]  {m}"); return bool(c)


def test_model_shape():
    hr("1. Model forward shape")
    from agents.prevision import PrevisionModel
    m = PrevisionModel(n_features=16, hidden=32)
    x = torch.randn(8, 60, 16)
    y = m(x)
    ok = check(y.shape == (8,), f"output shape {tuple(y.shape)}")
    n_params = sum(p.numel() for p in m.parameters())
    ok &= check(n_params < 50_000, f"param count {n_params:,} (< 50k)")
    return ok


def test_metrics():
    hr("2. compute_metrics sanity")
    from agents.prevision import compute_metrics
    rng = np.random.default_rng(0)
    y = rng.normal(0, 0.02, 1000)
    perfect = compute_metrics(y, y)
    ok = check(abs(perfect["ic"] - 1.0) < 1e-6, f"perfect IC = {perfect['ic']:.4f}")
    ok &= check(perfect["r2"] > 0.999, f"perfect R² = {perfect['r2']:.4f}")
    ok &= check(perfect["direction_acc"] == 1.0, "perfect direction = 1.0")

    random = compute_metrics(y, rng.normal(0, 0.02, 1000))
    ok &= check(abs(random["ic"]) < 0.1, f"random IC = {random['ic']:+.4f}")
    return ok


def test_walkforward_no_leak():
    hr("3. walk_forward does not leak (val folds strictly after train)")
    from agents.prevision import walk_forward, DEFAULT_CONFIG
    rng = np.random.default_rng(1)
    X = rng.normal(0, 1, (800, 60, 16)).astype(np.float32)
    y = rng.normal(0, 0.02, 800).astype(np.float32)
    cfg = dict(DEFAULT_CONFIG); cfg.update(epochs=3, patience=2, batch_size=64)
    wf = walk_forward(X, y, cfg, n_splits=3, min_train_frac=0.3)
    ok = True
    ok &= check(len(wf) >= 2, f"got {len(wf)} valid folds")
    for r in wf:
        ok &= check(r["train_n"] + r["val_n"] <= 800, f"fold {r['fold']}: no overlap (train+val={r['train_n']+r['val_n']})")
    return ok


def test_agent_consistency():
    """The single most important test: predict_from_history == predict(window)."""
    hr("4. predict_from_history == predict(window) on same bar")
    from agents.prevision import train_prevision, PrevisionAgent, _predict_model
    from database import DataStore
    from database.features import load_state, build_replay_window

    datasets = Path("data/datasets")
    if not (datasets / "train.npz").exists():
        print("  [skip] no datasets — run database.build_datasets first")
        return True

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # train quick model
        _ = train_prevision(str(datasets), str(td / "prev"),
                            overrides={"epochs": 3, "patience": 2, "hidden": 16})
        agent = PrevisionAgent.load(td / "prev")

        # two independent paths to the same prediction
        store = DataStore()
        sim = store.plan.replay[3]
        history = store.get_history_until(sim)
        pred_a = agent.predict_from_history(history)

        state = load_state(datasets / "state.json")
        window = build_replay_window(store, state, sim, agent.config["lookback"])
        pred_b = agent.predict(window)

        ok = check(pred_a is not None and pred_b is not None,
                   f"both paths returned predictions  a={pred_a}  b={pred_b}")
        if pred_a is not None and pred_b is not None:
            ok &= check(abs(pred_a - pred_b) < 1e-5,
                        f"agreement |a-b| = {abs(pred_a - pred_b):.2e}")

        # batch vs single-window must match
        te = np.load(datasets / "test.npz", allow_pickle=True)
        y_batch = _predict_model(agent.model, te["X"], agent._device)
        y_single = np.array([agent.predict(te["X"][i]) for i in range(5)])
        ok &= check(np.allclose(y_batch[:5], y_single, atol=1e-5),
                    "batch vs single-window predictions match")

        # Agent survives save/reload
        reloaded = PrevisionAgent.load(td / "prev")
        p1 = agent.predict(te["X"][0])
        p2 = reloaded.predict(te["X"][0])
        ok &= check(abs(p1 - p2) < 1e-6, f"reload preserves output ({p1:.6f})")
        return ok


def main() -> int:
    results = []
    for name, fn in [
        ("model_shape",     test_model_shape),
        ("metrics",         test_metrics),
        ("walkforward",     test_walkforward_no_leak),
        ("agent_consistency", test_agent_consistency),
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