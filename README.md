
# AMD AI Trader

An end-to-end, deterministic, audit-friendly trading engine for AMD stock.

Neural prediction → strategy → risk → execution → tamper-evident blockchain, plus a Streamlit dashboard.

**Status:** Research / learning project. The model has approximately zero edge (see [Model Quality](#model-quality)). The pipeline is production-grade plumbing around an honest baseline, not a money printer.

---

## What It Does

- **Replays** the last 4 weeks of AMD bars as if the cutoff were today, bar by bar, through the full decision stack.
- **Goes live** incrementally: each daily invocation catches up any new bars since the cursor (resumable, idempotent, crash-safe).
- **Records** every executed trade to a local SHA-256 hash chain with portfolio before/after — a tamper-evident audit trail from model version → signal → order → fill → block.
- **Verifies** the whole system is internally coherent in one command.
- **Visualizes** performance, operations, forecasting, and portfolio in a dark-minimalist Streamlit dashboard with a start/stop trading toggle.

---

## Architecture

```text
┌──────────────────────────────────────────────────────────────────┐
│                       main.py (orchestrator)                    │
│        replay pending bars · optional --live loop · pause gate   │
└──────────────────────────────┬───────────────────────────────────┘
                               │
              ┌────────────────┴────────────────┐
              ▼                                 ▼
┌──────────────────────────┐       ┌──────────────────────────────┐
│        database/        │       │            agents/           │
│                          │       │                              │
│ SQLite + OHLCV           │       │ prevision → strategie        │
│                          │       │ → risk → execution           │
│ split plan:              │       │                              │
│ train / test / replay    │       │ Each layer has its own       │
│                          │       │ JSONL journal                │
│ Leakage-proof as-of API  │       │                              │
└──────────────────────────┘       └──────────────┬───────────────┘
                                                 │
                                                 ▼
                                ┌──────────────────────────────┐
                                │         blockchain/          │
                                │                              │
                                │ Local SHA-256 chain          │
                                │ 1 block per fill             │
                                │ Portfolio before/after       │
                                └──────────────┬───────────────┘
                                               │
                                               ▼
                                ┌──────────────────────────────┐
                                │         dashboard/           │
                                │                              │
                                │ Streamlit, 4 views           │
                                │ Reads JSONL + chain          │
                                └──────────────────────────────┘
```

### The Time Contract

```text
TRAIN             TEST              REPLAY              LIVE
──────────────────┤─────────────────┤───────────────────┤──────────
                  ↑                 ↑                   ↑
             train/test         cutoff =             as_of =
             boundary           as_of - 28d           today
```

- `cutoff = today − 4 weeks`. The cutoff rolls daily.
- `train` + `test` contain all bars **strictly before cutoff**.
- `replay` contains bars from cutoff → today, processed bar-by-bar in `main.py`.
- Every agent queries `get_history_until(sim_date)` — the leakage firewall.
- No agent ever sees a future bar.

---

## Quick Start

### 1. Clone and Create a Virtual Environment

```bash
git clone https://github.com/<you>/amd-ai-trader.git
cd amd-ai-trader

python3.11 -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows
.venv\Scripts\activate

pip install -r requirements.txt
```

Python 3.11 or 3.12 is recommended.

### 2. Ingest Data, Build Datasets, and Train

Run this on the first setup only:

```bash
python -m database.ingest --full

python -m database.build_datasets \
    --full \
    --lookback 60 \
    --horizon 1

python -m agents.prevision
```

### 3. Run Everything

```bash
chmod +x run.sh
./run.sh
```

`run.sh` does the following:

1. Activates the virtual environment.
2. Replays pending bars.
3. Opens the dashboard at [http://localhost:8501](http://localhost:8501).

### 4. Verify the System

```bash
python verify_system.py
```

**13/13 checks passed** means every layer agrees on the same story.

---

## Daily Use

The cursor (`replay_state.last_processed_date` in SQLite) makes the engine catch-up safe.

Simply re-run `python main.py` each day.

### Replay Pending Bars and Exit

```bash
python main.py
```

### Replay, Then Enter the Live Loop

```bash
python main.py --live
```

The live loop ingests and processes data every hour. Press `Ctrl-C` to stop.

### Daily Automation with Cron

Example: run at 4:30 PM ET on weekdays.

```cron
30 21 * * 1-5 cd /path/to/amd-ai-trader && .venv/bin/python main.py >> data/logs/cron.log 2>&1
```

This example uses 21:30 UTC, corresponding to 4:30 PM Eastern Standard Time. Adjust the schedule for daylight saving time if needed.

Alternatively, use a systemd timer with `Persistent=true` to survive machine reboots.

---

## Project Structure

```text
amd-ai-trader/
├── main.py                    # Entry point (replay + live)
├── run.sh                     # Replay + dashboard launcher
├── verify_system.py            # 13-check cross-layer audit
├── requirements.txt
│
├── database/
│   ├── config.py               # HISTORY_START, LIVE_CUTOFF_WEEKS, etc.
│   ├── schema.sql              # prices + replay_state tables
│   ├── store.py                # DataStore — leakage-proof as-of API
│   ├── ingest.py               # yfinance → SQLite (idempotent upsert)
│   ├── features.py              # 16 features, scaler, window builders
│   └── build_datasets.py        # train.npz / test.npz + state.json
│
├── agents/
│   ├── prevision.py             # CNN+GRU regression, ~11k params, CPU
│   ├── strategie.py              # Prediction → target position ±1/0
│   ├── risk.py                  # Sizing, limits, halts, ledger
│   └── execution.py              # Slippage + fees → Fill, pipeline runner
│
├── blockchain/
│   └── chain.py                 # SHA-256 hash chain, tamper detection
│
├── dashboard/
│   ├── app.py                   # Streamlit entry
│   ├── theme.py                 # Dark palette, CSS, Plotly base
│   ├── state.py                 # Cached loaders
│   ├── controls.py              # Sidebar: start/stop trading
│   └── views/
│       ├── performance.py
│       ├── operations.py
│       ├── forecasting.py
│       └── portfolio.py
│
├── test_features.py              # Per-layer unit tests
├── test_prevision.py
├── test_strategie.py
├── test_risk.py
├── test_execution.py
├── test_blockchain.py
├── test_main.py
│
└── data/                         # Runtime state (gitignored)
    ├── amd.sqlite
    ├── datasets/                 # train.npz, test.npz, state.json
    ├── models/prevision/         # model.pt, metrics.json, state_used.json
    ├── journal/<run_id>/         # decisions.jsonl, risk.jsonl, orders.jsonl, fills.jsonl
    ├── blockchain/chain.jsonl
    └── trading.enabled           # Flag — dashboard toggles this
```

---

## Agents

| Agent | Input | Output | Journal |
|---|---|---|---|
| `prevision` | `(60, 16)` window | Next-day log-return prediction | — |
| `strategie` | Prediction + price | Target position `{-1, 0, +1}` | `decisions.jsonl` |
| `risk` | Decision + ledger | `RiskOrder` or rejection | `risk.jsonl` / `orders.jsonl` |
| `execution` | Approved order | Fill (slippage + fee applied) | `fills.jsonl` |
| `blockchain` | Fill + portfolio before/after | Hash-chained block | `chain.jsonl` |

Every journal line and every block carries:

- `model_version`
- `strategy_version`
- `risk_version`
- `execution_version`

These version identifiers are the cross-reference keys for a full audit trail.

---

## Model Quality

Be honest about this: **the model has no demonstrated edge.**

The baseline is:

| Metric | Walk-forward (n ≈ 9k) | Test (n = 59) |
|---|---:|---:|
| Information coefficient | ~ -0.003 | ~ +0.30 |
| Direction accuracy | ~ 0.49 | ~ 0.64 |
| R² | ~ -0.01 | ~ +0.04 |

Walk-forward is the honest number: no skill.

The test number is a statistical fluke on 59 points with a ±0.26 confidence interval. This is what one lucky 3-month window looks like, not evidence of an edge.

The frozen baseline lives in:

```text
data/models/prevision/metrics.json
```

Every future model change is measured against that file.

The point of this project is the pipeline — from as-of-safe data fetch through to a tamper-evident chain — not beating the market.

If and when the model improves, the infrastructure is ready for it.

---

## Verification

Per-layer tests prove each module respects its contract.

### Run Individual Tests

```bash
python test_features.py      # Purity, no lookahead, train-only fit
python test_prevision.py    # Shape, metrics, walk-forward, agent consistency
python test_strategie.py    # Gating, conviction, journal, determinism
python test_risk.py         # Sizing, gates, halts, journal, determinism
python test_execution.py    # Slippage, fees, ledger, roundtrip costs
python test_blockchain.py   # Hash chain, tamper detection, pipeline integration
python test_main.py        # Replay, idempotency, catch-up, reset
```

### Run the System Audit

```bash
python verify_system.py
```

The 13 cross-layer checks include:

- Hash integrity (payload + block re-derived from stored fields)
- Chain ordering + `prev_hash` links
- `fills.jsonl` ↔ `chain.jsonl` one-to-one correspondence
- Per-block ledger arithmetic (position, cash, equity identity)
- Portfolio continuity across blocks
- Summary ↔ chain ↔ cursor ↔ database agreement

**Exit code 0:** System is coherent.

**Exit code 1:** Names the exact block, count, or value that broke.

---

## Configuration

### Command-Line Options

| Option | Default | Meaning |
|---|---|---|
| `--capital` | `100000` | Starting equity in USD |
| `--chain` | `data/blockchain/chain.jsonl` | Hash chain location |
| `--interval` | `3600` | Live loop sleep interval in seconds |
| `--live` | Off | Continue running after replay |

### Tunable Parameters

Edit the relevant `DEFAULT_*_CONFIG` values.

| Layer | Parameter | Default | Effect |
|---|---|---:|---|
| Strategy | `gating_percentile` | 70 | Trade when `\|pred\|` > p70 of train predictions |
| Strategy | `allow_short` | `True` | Set to `False` to disable short positions |
| Risk | `max_position_notional_pct` | 0.20 | 20% equity per position cap |
| Risk | `max_daily_loss_pct` | 0.02 | Halt + flatten at -2% intraday |
| Risk | `max_drawdown_pct` | 0.10 | Halt + flatten at -10% from peak |
| Execution | `slippage_bps` | 3.0 | Adverse fill vs. bar close |
| Execution | `fee_bps` | 1.0 | Commission per side |

---

## Pause / Resume

`main.py` refuses to run if `data/trading.enabled` does not exist.

### Enable Trading

```bash
touch data/trading.enabled
```

### Disable Trading

```bash
rm data/trading.enabled
```

The dashboard sidebar has a **▶ Start / ⏸ Stop** button that flips this flag.

This is useful when you want to inspect a broken run without triggering new trades.

---

## Limitations

- **Simulated fills only.** Execution applies slippage and fees at bar close. There is no broker integration. This is a paper-trading system.
- **Daily bars only.** There is no intraday logic. The sleep interval affects data freshness, not correctness.
- **Single ticker.** Everything is wired around AMD. Multi-ticker support would require risk to track per-symbol positions.
- **No feature regime detection.** The training set spans 1980 → 2026, mixing the PC era with the AI era. A regime-aware model would help, but that is a `prevision-v2` concern, not an infrastructure concern.
- **Local chain only.** The SHA-256 hash chain is tamper-evident on disk, but it is not anchored to an external chain. For real settlement, periodically publish `head_hash` somewhere immutable.

---

## Disclaimer

This project is for research and educational purposes only.

It is not financial advice, and it is not a production brokerage system. The model has no demonstrated predictive edge, and simulated performance does not guarantee future results.

Use paper trading and independent validation before considering any real capital.
