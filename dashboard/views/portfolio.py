"""Portfolio view — current state, evolution, allocation."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ..theme import (
    stat_card, section, chart_layout,
    fmt_money, fmt_pct,
    GREEN, RED, BLUE, MUTED, PURPLE, ORANGE, BORDER, SURFACE,
)


def render(state: dict):
    chain = state["chain"]
    summary = state["latest_run"]["summary"] if state["latest_run"] else {}
    initial = summary.get("initial_capital", 100_000.0)

    # current state
    if chain:
        last = chain[-1]["portfolio_after"]
    else:
        last = {"cash": initial, "position": 0, "last_price": 0, "equity": initial}

    cash     = last["cash"]
    position = last["position"]
    price    = last["last_price"]
    equity   = last["equity"]
    pos_val  = position * price

    peak = max([b["portfolio_after"]["equity"] for b in chain] + [initial]) if chain else initial
    dd   = (equity - peak) / peak if peak > 0 else 0
    ret  = (equity - initial) / initial if initial > 0 else 0

    # ============================================================
    section("current state")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        stat_card("Equity", fmt_money(equity),
                  delta=fmt_pct(ret, signed=True),
                  color=GREEN if ret >= 0 else RED)
    with c2:
        stat_card("Cash", fmt_money(cash),
                  delta=f"{cash/equity*100:.1f}% of equity" if equity else "—")
    with c3:
        stat_card("Position", f"{position:+d} sh",
                  delta=fmt_money(pos_val),
                  color=GREEN if position > 0 else RED if position < 0 else MUTED)
    with c4:
        stat_card("Drawdown", fmt_pct(dd, signed=True),
                  delta=f"peak {fmt_money(peak)}",
                  color=RED if dd < -0.01 else MUTED)

    if not chain:
        st.info("No trades yet.")
        return

    # ============================================================
    section("evolution")

    df = pd.DataFrame([{
        "timestamp": b["timestamp"],
        "cash":      b["portfolio_after"]["cash"],
        "position":  b["portfolio_after"]["position"],
        "price":     b["portfolio_after"]["last_price"],
        "equity":    b["portfolio_after"]["equity"],
    } for b in chain])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["pos_val"] = df["position"] * df["price"]
    df = pd.concat([
        pd.DataFrame([{"timestamp": df["timestamp"].iloc[0] - pd.Timedelta(days=1),
                       "cash": initial, "position": 0, "price": 0,
                       "equity": initial, "pos_val": 0}]),
        df,
    ], ignore_index=True)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["timestamp"], y=df["cash"],
        mode="lines", name="cash",
        line=dict(color=BLUE, width=2),
        hovertemplate="%{x|%b %d}<br>cash $%{y:,.0f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=df["timestamp"], y=df["pos_val"],
        mode="lines", name="position value",
        line=dict(color=PURPLE, width=2),
        hovertemplate="%{x|%b %d}<br>pos $%{y:,.0f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=df["timestamp"], y=df["equity"],
        mode="lines", name="equity",
        line=dict(color=GREEN, width=2.5),
        hovertemplate="%{x|%b %d}<br>equity $%{y:,.0f}<extra></extra>",
    ))
    fig.update_layout(**chart_layout(
        "cash · position value · total equity", height=340,
        showlegend=True,
        legend=dict(orientation="h", y=1.1, x=0, font=dict(color=MUTED, size=11)),
    ))
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    # ============================================================
    section("position over time")

    fig_p = go.Figure()
    fig_p.add_trace(go.Scatter(
        x=df["timestamp"], y=df["position"],
        mode="lines", line=dict(color=ORANGE, width=1.5),
        fill="tozeroy", fillcolor="rgba(210,153,34,0.08)",
        hovertemplate="%{x|%b %d}<br>%{y:+d} shares<extra></extra>",
    ))
    fig_p.add_hline(y=0, line=dict(color=MUTED, width=1))
    fig_p.update_layout(**chart_layout("position (shares)", height=240))
    st.plotly_chart(fig_p, use_container_width=True, config={"displayModeBar": False})

    # ============================================================
    section("allocation")
    alloc = pd.DataFrame({
        "bucket": ["cash", "long" if position >= 0 else "short"],
        "value":  [cash, abs(pos_val)],
    })
    colors_alloc = [BLUE, GREEN if position > 0 else RED if position < 0 else MUTED]

    fig_a = go.Figure(go.Pie(
        labels=alloc["bucket"], values=alloc["value"],
        hole=0.65,
        marker=dict(colors=colors_alloc, line=dict(color=SURFACE, width=2)),
        textinfo="label+percent",
        textfont=dict(color="#0a0e14", size=12),
        hovertemplate="%{label}<br>$%{value:,.2f}<br>%{percent}<extra></extra>",
    ))
    fig_a.update_layout(**chart_layout(f"current allocation · ${equity:,.2f}",
                                       height=340))
    st.plotly_chart(fig_a, use_container_width=True, config={"displayModeBar": False})