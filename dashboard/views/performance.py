"""Performance view — profit, returns, drawdown, Sharpe, trades, MAE/RMSE."""
from __future__ import annotations
import math
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ..theme import (
    stat_card, section, chart_layout,
    fmt_money, fmt_money_signed, fmt_pct, fmt_int,
    GREEN, RED, BLUE, MUTED, BORDER, SURFACE, PURPLE, ORANGE,
)


def _equity_series(chain: list[dict], initial: float) -> pd.DataFrame:
    """Build equity curve from chain portfolio_after snapshots."""
    if not chain:
        return pd.DataFrame(columns=["timestamp", "equity", "position"])
    rows = [{"timestamp": chain[0]["timestamp"], "equity": initial, "position": 0}]
    for b in chain:
        rows.append({
            "timestamp": b["timestamp"],
            "equity":    b["portfolio_after"]["equity"],
            "position":  b["portfolio_after"]["position"],
        })
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.drop_duplicates("timestamp", keep="last").reset_index(drop=True)


def _roundtrips(chain: list[dict]) -> list[dict]:
    """A roundtrip = one entry (0→nonzero) to one exit (nonzero→0) or flip."""
    out, entry, prev_pos = [], None, 0
    for b in chain:
        before = b["portfolio_before"]["position"]
        after  = b["portfolio_after"]["position"]
        if prev_pos == 0 and after != 0:
            entry = {"ts": b["timestamp"], "equity": b["portfolio_before"]["equity"],
                     "dir": 1 if after > 0 else -1}
        elif prev_pos != 0 and after == 0 and entry:
            out.append({**entry, "exit_ts": b["timestamp"],
                        "pnl": b["portfolio_after"]["equity"] - entry["equity"]})
            entry = None
        elif entry and prev_pos != 0 and after != 0 and (prev_pos > 0) != (after > 0):
            out.append({**entry, "exit_ts": b["timestamp"],
                        "pnl": b["portfolio_before"]["equity"] - entry["equity"]})
            entry = {"ts": b["timestamp"], "equity": b["portfolio_before"]["equity"],
                     "dir": 1 if after > 0 else -1}
        prev_pos = after
    if entry:
        last = chain[-1]["portfolio_after"]
        out.append({**entry, "exit_ts": "open",
                    "pnl": last["equity"] - entry["equity"]})
    return out


def render(state: dict):
    if not state["chain"]:
        st.info("No trades yet. Click **Start trading** in the sidebar, then run `python main.py`.")
        return

    summary = state["latest_run"]["summary"] if state["latest_run"] else {}
    initial = summary.get("initial_capital", 100_000.0)
    chain   = state["chain"]
    eq      = _equity_series(chain, initial)

    final_eq     = eq["equity"].iloc[-1]
    net_pnl      = final_eq - initial
    total_ret    = net_pnl / initial
    total_fees   = summary.get("total_fees", 0.0)
    total_slip   = summary.get("total_slippage_cost", 0.0)
    gross_pnl    = net_pnl + total_fees + total_slip

    # daily returns
    eq["ret"] = eq["equity"].pct_change().fillna(0)
    rets = eq["ret"].values[1:]
    n    = max(len(rets), 1)
    ann  = (1 + total_ret) ** (252 / n) - 1 if total_ret > -1 else -1.0

    # drawdown
    peak = eq["equity"].cummax()
    dd   = (eq["equity"] - peak) / peak
    max_dd = dd.min()

    # sharpe
    if len(rets) > 1 and np.std(rets) > 0:
        sharpe = float(np.mean(rets) / np.std(rets) * math.sqrt(252))
    else:
        sharpe = 0.0

    # trades
    roundtrips = _roundtrips(chain)
    n_trades   = len(roundtrips)
    n_wins     = sum(1 for r in roundtrips if r["pnl"] > 0)
    win_rate   = n_wins / n_trades if n_trades else 0.0

    # MAE/RMSE from model metrics
    wf  = state["model_metrics"].get("walk_forward_mean", {})
    mae = wf.get("mae", 0.0)
    rmse = wf.get("mse", 0.0) ** 0.5

    # ============================================================
    section("summary")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        color = GREEN if net_pnl >= 0 else RED
        stat_card("Net P&L", fmt_money_signed(net_pnl),
                  delta=f"{total_ret*100:+.3f}%", color=color)
    with c2:
        stat_card("Gross P&L", fmt_money_signed(gross_pnl),
                  delta=f"before {fmt_money(total_fees+total_slip)} costs",
                  color=GREEN if gross_pnl >= 0 else RED)
    with c3:
        stat_card("Annualized return", fmt_pct(ann),
                  delta=f"{n} trading days", color=GREEN if ann >= 0 else RED)
    with c4:
        stat_card("Sharpe ratio", f"{sharpe:.2f}",
                  delta="252-day basis", color=GREEN if sharpe > 0 else MUTED)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        stat_card("Max drawdown", fmt_pct(max_dd, signed=False),
                  delta=f"peak ${peak.max():,.0f}", color=RED)
    with c2:
        stat_card("Trades", fmt_int(n_trades), delta=f"{len(chain)} fills")
    with c3:
        stat_card("Win rate", f"{win_rate*100:.1f}%",
                  delta=f"{n_wins}/{n_trades}",
                  color=GREEN if win_rate >= 0.5 else RED)
    with c4:
        stat_card("MAE / RMSE", f"{mae:.5f} / {rmse:.5f}", delta="walk-forward")

    # ============================================================
    section("equity & drawdown")

    # equity curve
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=eq["timestamp"], y=eq["equity"], mode="lines",
        line=dict(color=BLUE, width=2),
        fill="tozeroy", fillcolor="rgba(88,166,255,0.08)",
        hovertemplate="%{x|%Y-%m-%d}<br>$%{y:,.2f}<extra></extra>",
    ))
    fig.add_hline(y=initial, line=dict(color=MUTED, width=1, dash="dash"),
                  annotation_text="initial", annotation_position="right")
    fig.update_layout(**chart_layout("", height=320))
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    # drawdown
    fig_dd = go.Figure()
    fig_dd.add_trace(go.Scatter(
        x=eq["timestamp"], y=dd * 100, mode="lines",
        line=dict(color=RED, width=1.5),
        fill="tozeroy", fillcolor="rgba(248,81,73,0.10)",
        hovertemplate="%{x|%Y-%m-%d}<br>%{y:.2f}%<extra></extra>",
    ))
    fig_dd.update_layout(**chart_layout("drawdown from peak (%)", height=200))
    st.plotly_chart(fig_dd, use_container_width=True, config={"displayModeBar": False})

    # ============================================================
    section("returns distribution")

    fig_r = go.Figure()
    fig_r.add_trace(go.Histogram(
        x=rets * 100, nbinsx=20,
        marker_color=BLUE, opacity=0.75,
        hovertemplate="return %{x:.2f}%<br>%{y} bars<extra></extra>",
    ))
    fig_r.update_layout(**chart_layout(f"daily returns · n={len(rets)}", height=260))
    fig_r.update_xaxes(title="return (%)")
    st.plotly_chart(fig_r, use_container_width=True, config={"displayModeBar": False})

    # ============================================================
    if roundtrips:
        section("roundtrip P&L")
        rt_df = pd.DataFrame(roundtrips)
        colors = [GREEN if p > 0 else RED for p in rt_df["pnl"]]
        fig_rt = go.Figure(go.Bar(
            x=list(range(1, len(rt_df) + 1)),
            y=rt_df["pnl"],
            marker_color=colors,
            hovertemplate="trade %{x}<br>P&L $%{y:.2f}<extra></extra>",
        ))
        fig_rt.update_layout(**chart_layout("per-trade P&L", height=240))
        fig_rt.update_xaxes(title="trade #")
        st.plotly_chart(fig_rt, use_container_width=True,
                        config={"displayModeBar": False})