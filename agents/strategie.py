"""
Strategy agent — converts a next-day log-return prediction into a
target position { -1, 0, +1 } and journals the decision.

Contract:
  - Stateless per bar (no position tracking; risk manager owns that).
  - Never reads test.npz. Only thresholds tied to train-label distribution.
  - Every decision is auditable: model_version + strategy_version + journal.
  - Same decide() call is used in replay and live.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


DEFAULT_STRATEGY_CONFIG = {
    "ticker":            "AMD",
    "gating_percentile": 70,      # trade when |pred| > p70 of train |pred|
    "conviction_cap":    3.0,
    "allow_short":       True,
    "version":           "0.2.0",
}


# --------------------------------------------------------------------------- #
#  Decision record (this is what the journal and blockchain consume)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Decision:
    ts:              str        # ISO date of the bar the decision was made on
    ticker:          str
    target_position: int        # -1 / 0 / +1
    pred_logret:     float
    conviction:      float      # |pred| / σ(y_train), clipped
    price:           float      # close at decision time
    model_version:   str        # sha256[:16] of model.pt + state_used.json
    strategy_version: str
    reason:          str

    def to_json(self) -> str:
        return json.dumps(asdict(self))


def model_fingerprint(model_dir: str | Path) -> str:
    """SHA-256 of model.pt + state_used.json — 16 hex chars."""
    h = hashlib.sha256()
    for name in ("model.pt", "state_used.json"):
        p = Path(model_dir) / name
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


# --------------------------------------------------------------------------- #
#  Strategy agent
# --------------------------------------------------------------------------- #
class StrategyAgent:
    def __init__(
        self,
        threshold: float,             # absolute |pred| cutoff, from train predictions
        reference_scale: float,       # std of train predictions, for conviction
        config: dict | None = None,
        model_dir: str | Path | None = None,
        journal_path: str | Path | None = None,
    ):
        self.cfg = dict(DEFAULT_STRATEGY_CONFIG)
        if config:
            self.cfg.update(config)

        self.threshold       = float(threshold)
        self.reference_scale = max(float(reference_scale), 1e-9)
        self.model_version   = (
            model_fingerprint(model_dir) if model_dir is not None else "unknown"
        )
        self.journal_path = Path(journal_path) if journal_path else None
        if self.journal_path:
            self.journal_path.parent.mkdir(parents=True, exist_ok=True)

    def decide(self, ts, pred_logret, price) -> Decision:
        if not np.isfinite(pred_logret):
            return self._flat(ts, price, reason="non_finite_prediction")

        conviction = min(abs(pred_logret) / self.reference_scale,
                         self.cfg["conviction_cap"])

        if abs(pred_logret) < self.threshold:
            target, reason = 0, (
                f"below_threshold |pred|={abs(pred_logret):.6f} < {self.threshold:.6f}"
            )
        elif pred_logret > 0:
            target, reason = 1, f"long_signal pred={pred_logret:+.6f}"
        elif self.cfg["allow_short"]:
            target, reason = -1, f"short_signal pred={pred_logret:+.6f}"
        else:
            target, reason = 0, f"short_disabled pred={pred_logret:+.6f}"

        d = Decision(
            ts=ts, ticker=self.cfg["ticker"], target_position=target,
            pred_logret=float(pred_logret), conviction=float(conviction),
            price=float(price), model_version=self.model_version,
            strategy_version=self.cfg["version"], reason=reason,
        )
        self._journal(d)
        return d

    def info(self) -> dict:
        return dict(
            strategy_version=self.cfg["version"],
            model_version=self.model_version,
            threshold=self.threshold,
            reference_scale=self.reference_scale,
            journal=str(self.journal_path) if self.journal_path else None,
            config=self.cfg,
        )
        
    def _flat(self, ts, price, reason: str) -> Decision:
        d = Decision(ts=ts, ticker=self.cfg["ticker"], target_position=0,
                     pred_logret=0.0, conviction=0.0, price=float(price),
                     model_version=self.model_version,
                     strategy_version=self.cfg["version"], reason=reason)
        self._journal(d)
        return d

    def _journal(self, d: Decision) -> None:
        if self.journal_path:
            with self.journal_path.open("a") as f:
                f.write(d.to_json() + "\n")

# --------------------------------------------------------------------------- #
#  Replay runner — standalone (does NOT touch replay_state)
# --------------------------------------------------------------------------- #
def run_replay_strategy(store, prevision, out_root="data/journal",
                        datasets_dir="data/datasets") -> Path:
    from agents.prevision import train_prediction_distribution

    # 1. calibrate threshold + reference scale from train predictions
    dist = train_prediction_distribution(prevision, datasets_dir)
    p    = DEFAULT_STRATEGY_CONFIG["gating_percentile"]
    threshold = dist[f"abs_p{p}"]
    reference = dist["std"]
    print(f"[calibration] pred_std={reference:.6f}  p{p}={threshold:.6f}")

    run_id  = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(out_root) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    journal = run_dir / "decisions.jsonl"

    strategy = StrategyAgent(
        threshold=threshold,
        reference_scale=reference,
        model_dir=prevision.model_dir,
        journal_path=journal,
    )

    counts = Counter(); preds = []
    for d in store.plan.replay:
        history = store.get_history_until(d)
        pred = prevision.predict_from_history(history)
        if pred is None:
            continue
        price = float(history["close"].iloc[-1])
        decision = strategy.decide(ts=d, pred_logret=pred, price=price)
        counts[decision.target_position] += 1
        preds.append(pred)

    summary = {
        "run_id":              run_id,
        "n_decisions":         sum(counts.values()),
        "longs":               counts.get(1, 0),
        "shorts":              counts.get(-1, 0),
        "flats":               counts.get(0, 0),
        "pred_std":            float(np.std(preds)) if preds else 0.0,
        "pred_mean":           float(np.mean(preds)) if preds else 0.0,
        "threshold":           strategy.threshold,
        "reference_scale":     strategy.reference_scale,
        "gating_percentile":   p,
        "model_version":       strategy.model_version,
        "strategy_version":    strategy.cfg["version"],
        "journal":             str(journal),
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
    run_dir   = run_replay_strategy(store, prevision, out_root=args.out)
    print(f"\njournal → {run_dir}/decisions.jsonl")