"""Operations view — every trade, filterable."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ..theme import (
    stat_card, section, chart_layout,
    fmt_money, fmt_money_signed, fmt_int,
    GREEN, RED, BLUE, MUTED, ORANGE,
)


def render(state: dict):
    if not state["chain"]:
        st.info("No trades yet.")
        return

    chain = state["chain"]

    # flatten chain → tabular
    rows = []
    for b in chain:
        a  = b["action"]
        s  = b["signal"]
        pb = b["portfolio_before"]
        pa = b["portfolio_after"]
        pnl = pa["equity"] - pb["equity"]
        rows.append({
            "block":     b["block_id"],
            "date":      b["timestamp"],
            "side":      a["side"].upper(),
            "qty":       a["qty"],
            "price":     a["fill_price"],
            "notional":  a["notional"],
            "fee":       a["fee"],
            "slippage":  round(a["fill_price"] - a["order_price"], 4),
            "pos_before": pb["position"],
            "pos_after":  pa["position"],
            "eq_before":  pb["equity"],
            "eq_after":   pa["equity"],
            "trade_pnl":  round(pnl, 2),
            "pred":       s["pred_logret"],
            "conv":       s["conviction"],
            "target":     s["target_position"],
            "fill_id":    a["fill_id"],
        })
    df = pd.DataFrame(rows)

    # ============================================================
    section("filters")
    c1, c2, c3 = st.columns([1, 1, 2])
    with c1:
        sides = st.multiselect("Side", ["BUY", "SELL"],
                               default=["BUY", "SELL"])
    with c2:
        targets = st.multiselect("Target", [-1, 0, 1], default=[-1, 0, 1],
                                 format_func=lambda x: f"{x:+d}")
    with c3:
        dates = pd.to_datetime(df["date"])
        lo, hi = dates.min().date(), dates.max().date()
        rng = st.date_input("Date range", value=(lo, hi),
                            min_value=lo, max_value=hi)

    mask = df["side"].isin(sides) & df["target"].isin(targets)
    if isinstance(rng, tuple) and len(rng) == 2:
        mask &= (dates >= pd.Timestamp(rng[0])) & (dates <= pd.Timestamp(rng[1]) + pd.Timedelta(days=1))
    view = df[mask].copy()

    # ============================================================
    section("aggregate")
    n = len(view)
    buys  = int((view["side"] == "BUY").sum())
    sells = int((view["side"] == "SELL").sum())
    fees  = float(view["fee"].sum())
    gross = float((view["side"].map({"BUY": 1, "SELL": -1}) * view["notional"]).sum())
    pnl   = float(view["trade_pnl"].sum())

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        stat_card("Fills", fmt_int(n), delta=f"{buys} buys · {sells} sells")
    with c2:
        stat_card("Fees paid", fmt_money(fees), delta=f"{n} transactions")
    with c3:
        stat_card("Net flow", fmt_money_signed(gross),
                  delta="buys − sells notional", color=BLUE)
    with c4:
        stat_card("Realized P&L (sum)", fmt_money_signed(pnl),
                  color=GREEN if pnl >= 0 else RED)

    # ============================================================
    section("transactions")

    display = view[[
        "block", "date", "side", "qty", "price", "notional", "fee",
        "slippage", "pos_before", "pos_after", "trade_pnl",
        "pred", "conv", "target", "fill_id",
    ]].copy()
    display.columns = [
        "#", "date", "side", "qty", "fill price", "notional", "fee",
        "slip", "pos →", "→ pos", "P&L", "pred", "conv", "target", "fill_id",
    ]

    st.dataframe(
        display,
        use_container_width=True,
        height=min(420, 38 + 35 * len(display)),
        hide_index=True,
        column_config={
            "fill price": st.column_config.NumberColumn(format="$%.2f"),
            "notional":   st.column_config.NumberColumn(format="$%.2f"),
            "fee":        st.column_config.NumberColumn(format="$%.4f"),
            "slip":       st.column_config.NumberColumn(format="$%.4f"),
            "P&L":        st.column_config.NumberColumn(format="%+.2f"),
            "pred":       st.column_config.NumberColumn(format="%.5f"),
            "conv":       st.column_config.NumberColumn(format="%.2f"),
            "target":     st.column_config.NumberColumn(format="%+d"),
        },
    )

    # ============================================================
    section("costs per fill")
    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="fee", x=view["date"], y=view["fee"],
        marker_color=ORANGE,
        hovertemplate="fee $%{y:.4f}<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        name="slippage $", x=view["date"],
        y=(view["slippage"].abs() * view["qty"]).round(4),
        marker_color=RED,
        hovertemplate="slip $%{y:.4f}<extra></extra>",
    ))
    fig.update_layout(**chart_layout(
        "per-fill costs", height=260,
        showlegend=True, barmode="stack",
        legend=dict(orientation="h", y=1.1, x=0, font=dict(color=MUTED, size=11)),
    ))