"""
Prevision agent — small CPU model that predicts next-day log-return
from a (lookback, n_features) window.

Leakage contract:
  - Trains only on  X_train, y_train  from data/datasets/train.npz
  - Holds out on      X_test,  y_test  from data/datasets/test.npz  (once)
  - Scaler is `state_used.json`, saved next to the model so they can never
    desync. Agent never re-fits.
  - At inference, both `predict(window)` and `predict_from_history(df)` use
    the same scaled representation → identical outputs on same bar.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from database.features import FeatureState, load_state, save_state, compute_features


DEFAULT_CONFIG = {
    "lookback":      60,
    "horizon":       1,
    "hidden":        32,
    "dropout":       0.2,
    "batch_size":    128,
    "lr":            1e-3,
    "weight_decay":  1e-4,
    "epochs":        40,
    "patience":      8,
    "seed":          42,
    "device":        "cpu",
}


# --------------------------------------------------------------------------- #
#  Model
# --------------------------------------------------------------------------- #
class PrevisionModel(nn.Module):
    def __init__(self, n_features: int, hidden: int = 32, dropout: float = 0.2):
        super().__init__()
        self.conv1 = nn.Conv1d(n_features, hidden, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
        self.drop  = nn.Dropout(dropout)
        self.gru   = nn.GRU(hidden, hidden, batch_first=True)
        self.fc    = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # (B, T, F) → (B,)
        x = x.transpose(1, 2)                    # (B, F, T) for Conv1d
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = x.transpose(1, 2)                    # (B, T, H)
        x = self.drop(x)
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :]).squeeze(-1)


# --------------------------------------------------------------------------- #
#  Helpers
# --------------------------------------------------------------------------- #
class _WindowDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).float()

    def __len__(self)  -> int:  return len(self.y)
    def __getitem__(self, i):   return self.X[i], self.y[i]


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    mse = float(np.mean((y_true - y_pred) ** 2))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    var = float(np.var(y_true))
    r2  = 1.0 - mse / var if var > 0 else 0.0
    direction = float(np.mean(np.sign(y_true) == np.sign(y_pred)))
    std_p, std_t = float(np.std(y_pred)), float(np.std(y_true))
    ic = float(np.corrcoef(y_true, y_pred)[0, 1]) if std_p > 0 and std_t > 0 else 0.0
    return dict(mse=mse, mae=mae, rmse=mse ** 0.5, r2=r2,
                direction_acc=direction, ic=ic, n=int(len(y_true)))


def _predict_model(model, X: np.ndarray, device, batch_size: int = 512) -> np.ndarray:
    model.eval()
    device = torch.device(device)
    out = []
    X_t = torch.from_numpy(X).float()
    with torch.no_grad():
        for i in range(0, len(X_t), batch_size):
            xb = X_t[i:i + batch_size].to(device)
            out.append(model(xb).cpu().numpy())
    return np.concatenate(out) if out else np.empty(0)


def _train_one(model, X_tr, y_tr, X_val, y_val, cfg) -> tuple[nn.Module, float]:
    device = torch.device(cfg["device"])
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    loss_fn = nn.MSELoss()

    loader = DataLoader(_WindowDataset(X_tr, y_tr), batch_size=cfg["batch_size"], shuffle=True)
    val_X = torch.from_numpy(X_val).float().to(device)
    val_y = torch.from_numpy(y_val).float().to(device)

    best_val, best_state, patience_left = float("inf"), None, cfg["patience"]
    for _ in range(cfg["epochs"]):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(val_X), val_y).item()
        if val_loss < best_val - 1e-7:
            best_val, patience_left = val_loss, cfg["patience"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_val


def walk_forward(X_tr, y_tr, cfg, n_splits: int = 4, min_train_frac: float = 0.3) -> list[dict]:
    n = len(y_tr)
    split_size = n // (n_splits + 1)
    out = []
    for k in range(n_splits):
        tr_end = int(n * (min_train_frac + (1 - min_train_frac) * k / n_splits))
        tr_end = max(tr_end, int(n * min_train_frac))
        va_end = min(tr_end + split_size, n)
        if va_end - tr_end < 50:
            continue
        _set_seed(cfg["seed"] + k)
        m = PrevisionModel(X_tr.shape[2], hidden=cfg["hidden"], dropout=cfg["dropout"])
        m, _ = _train_one(m, X_tr[:tr_end], y_tr[:tr_end],
                          X_tr[tr_end:va_end], y_tr[tr_end:va_end], cfg)
        yp = _predict_model(m, X_tr[tr_end:va_end], cfg["device"])
        r = compute_metrics(y_tr[tr_end:va_end], yp)
        r.update(fold=k, train_n=int(tr_end), val_n=int(va_end - tr_end))
        out.append(r)
    return out


# --------------------------------------------------------------------------- #
#  Agent
# --------------------------------------------------------------------------- #
class PrevisionAgent:
    def __init__(self, model, state: FeatureState, config: dict, metrics: dict, model_dir: Path):
        self.model = model.to(torch.device(config.get("device", "cpu"))).eval()
        self.state = state
        self.config = config
        self.metrics = metrics
        self.model_dir = Path(model_dir)
        self._device = torch.device(config.get("device", "cpu"))

    @classmethod
    def load(cls, model_dir: str | Path) -> "PrevisionAgent":
        d = Path(model_dir)
        ckpt   = torch.load(d / "model.pt", map_location="cpu", weights_only=False)
        state  = load_state(d / "state_used.json")
        metrics = json.loads((d / "metrics.json").read_text())
        m = PrevisionModel(ckpt["n_features"], **ckpt["arch"])
        m.load_state_dict(ckpt["state_dict"])
        return cls(m, state, ckpt["config"], metrics, d)

    # ---- inference -------------------------------------------------------- #
    def predict(self, window: np.ndarray) -> float:
        """window: (T, F) or (1, T, F). Must already be scaled with self.state."""
        w = np.asarray(window, dtype=np.float32)
        if w.ndim == 2:
            w = w[np.newaxis, ...]
        assert w.shape[0] == 1,              f"expected batch=1, got {w.shape}"
        assert w.shape[1] == self.config["lookback"], f"lookback mismatch: {w.shape[1]}"
        assert w.shape[2] == len(self.state.columns), f"feature count mismatch: {w.shape[2]}"
        return float(_predict_model(self.model, w, self._device)[0])

    def predict_from_history(self, history: pd.DataFrame) -> float | None:
        """
        history: raw OHLCV DataFrame up to AND INCLUDING the bar we predict from.
        Returns next-day log-return prediction, or None if insufficient history.
        """
        lookback = self.config["lookback"]
        if len(history) < lookback + self.state.warmup:
            return None
        feats = compute_features(history).iloc[-lookback:]
        if feats.isna().any().any():
            return None
        raw = feats.values.astype(np.float32)
        scaled = (raw - self.state.mean) / self.state.std
        return self.predict(scaled)

    def info(self) -> dict:
        return dict(
            model_dir=str(self.model_dir),
            lookback=self.config["lookback"],
            horizon=self.config["horizon"],
            n_features=len(self.state.columns),
            features=self.state.columns,
            metrics=self.metrics,
        )


# --------------------------------------------------------------------------- #
#  Trainer
# --------------------------------------------------------------------------- #
def train_prevision(datasets_dir="data/datasets",
                    model_dir="data/models/prevision",
                    overrides: dict | None = None) -> dict:
    datasets_dir, model_dir = Path(datasets_dir), Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    state = load_state(datasets_dir / "state.json")
    tr = np.load(datasets_dir / "train.npz", allow_pickle=True)
    te = np.load(datasets_dir / "test.npz",  allow_pickle=True)
    X_tr, y_tr = tr["X"].astype(np.float32), tr["y"].astype(np.float32)
    X_te, y_te = te["X"].astype(np.float32), te["y"].astype(np.float32)

    cfg = dict(DEFAULT_CONFIG)
    if overrides:
        cfg.update(overrides)

    print(f"train: X={X_tr.shape}  y={y_tr.shape}")
    print(f"test : X={X_te.shape}  y={y_te.shape}")
    print(f"features={len(state.columns)}  lookback={cfg['lookback']}  horizon={cfg['horizon']}")

    print("\n[walk-forward on train]")
    wf = walk_forward(X_tr, y_tr, cfg)
    for r in wf:
        print(f"  fold {r['fold']}: val_n={r['val_n']:5d}  "
              f"ic={r['ic']:+.4f}  dir={r['direction_acc']:.3f}  "
              f"r2={r['r2']:+.4f}  mse={r['mse']:.6f}")
    wf_mean = {k: float(np.mean([r[k] for r in wf]))
               for k in ("ic", "direction_acc", "r2", "mse", "mae")}
    print(f"  mean: ic={wf_mean['ic']:+.4f}  dir={wf_mean['direction_acc']:.3f}  "
          f"r2={wf_mean['r2']:+.4f}")

    print("\n[final train on full train]")
    _set_seed(cfg["seed"])
    n_val = max(1, int(0.1 * len(y_tr)))
    model = PrevisionModel(X_tr.shape[2], hidden=cfg["hidden"], dropout=cfg["dropout"])
    model, final_val = _train_one(model, X_tr[:-n_val], y_tr[:-n_val],
                                  X_tr[-n_val:], y_tr[-n_val:], cfg)
    print(f"  final_val_mse = {final_val:.6f}")

    print("\n[test holdout — evaluated once]")
    yp_te = _predict_model(model, X_te, cfg["device"])
    test_metrics = compute_metrics(y_te, yp_te)
    baseline = dict(mse=float(np.var(y_te)), r2=0.0)   # predict-zero baseline
    for k, v in test_metrics.items():
        print(f"  {k:>14}: {v}")

    save_state(state, model_dir / "state_used.json")
    torch.save({
        "state_dict": model.state_dict(),
        "n_features": len(state.columns),
        "arch":       {"hidden": cfg["hidden"], "dropout": cfg["dropout"]},
        "config":     cfg,
    }, model_dir / "model.pt")

    metrics = {
        "walk_forward":       wf,
        "walk_forward_mean":  wf_mean,
        "test":               test_metrics,
        "test_baseline_zero": baseline,
        "config":             cfg,
        "data": {
            "train_dates": [str(tr["dates"][0]), str(tr["dates"][-1])],
            "test_dates":  [str(te["dates"][0]), str(te["dates"][-1])],
            "state_fit_range": [state.fit_start, state.fit_end],
        },
    }
    (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nsaved → {model_dir.resolve()}")
    return metrics

def train_prediction_distribution(prevision: "PrevisionAgent",
                                  datasets_dir: str | Path = "data/datasets") -> dict:
    """Prediction distribution stats on train — threshold calibration source."""
    tr = np.load(Path(datasets_dir) / "train.npz", allow_pickle=True)
    X  = tr["X"].astype(np.float32)
    preds = _predict_model(prevision.model, X, prevision._device)
    ap    = np.abs(preds)
    return {
        "std":     float(np.std(preds)),
        "mean":    float(np.mean(preds)),
        "abs_p50": float(np.percentile(ap, 50)),
        "abs_p70": float(np.percentile(ap, 70)),
        "abs_p80": float(np.percentile(ap, 80)),
        "abs_p90": float(np.percentile(ap, 90)),
    }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="data/datasets")
    ap.add_argument("--out",      default="data/models/prevision")
    ap.add_argument("--device",   default="cpu")
    ap.add_argument("--epochs",   type=int, default=DEFAULT_CONFIG["epochs"])
    ap.add_argument("--hidden",   type=int, default=DEFAULT_CONFIG["hidden"])
    args = ap.parse_args()
    train_prevision(args.datasets, args.out, overrides={
        "device": args.device, "epochs": args.epochs, "hidden": args.hidden,
    })