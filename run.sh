#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# ---- venv ----
if [ -d ".venv" ]; then
  source .venv/bin/activate
fi

# ---- ensure trading is enabled ----
if [ ! -f "data/trading.enabled" ]; then
  echo "[run] creating data/trading.enabled"
  mkdir -p data
  touch data/trading.enabled
fi

# ---- 1. pipeline (replay any pending bars) ----
echo "[run] 1/2  pipeline…"
python main.py

# ---- 2. dashboard (blocks until Ctrl-C) ----
echo "[run] 2/2  dashboard → http://localhost:8501"
exec streamlit run dashboard/app.py